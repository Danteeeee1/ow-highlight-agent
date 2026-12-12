"""L1 nameplate channel (Overwatch): who is the recorder?

OW2 carries the player's name tag at the BOTTOM-LEFT of the HUD - hero
portrait, level badge and the name text next to it. It is the only place
where the recorder's own name is printed continuously, which makes it a
far more direct source of "who is the target user" than inferring the
name from kill-feed votes.

It also doubles as a POV signal: while spectating (after death), the
nameplate switches to the VIEWED player's name + portrait, exactly like
the CS2 bottom info card. A stretch of stable non-owner names means the
footage is through someone else's eyes.

Pipeline position: BEFORE the OCR channel runs, so the name it reads is
injected into cfg["ocr"]["player_name"] and every downstream consumer
(kill-feed own-row judgement, player-name canonicalisation, VLM player
hints) inherits it. Together with the kill feed this becomes the user's
requested cross-check: a feed row whose KILLER name matches the
nameplate name is the recorder's own kill.

Measured on 1920x1080 footage: nameplate box spans roughly
x 60-560 / y 920-1060 (portrait + name + hp digits). OCR noise to
filter: hp pairs ("525|525"), level digits ("1"/"2" or glued to the
name "1LDWMD"), lobby/heroes UI words, single-letter combat junk.

Dependencies: rapidocr - same as the OCR channel; degrades gracefully.
"""
from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

from .util import NO_WINDOW, ToolError, ffmpeg_bin, log, read_exact


class NameplateNotReady(ToolError):
    """The nameplate channel cannot run (missing rapidocr)."""


# 名字条小 ROI（相对坐标，1920x1080 实测 x158 y956 260x60）：
# 只框住「等级数字+名字」条——不含血量条与半透明背景的世界画面。
# 实测读数比大 ROI 更干净（背景噪声字消失、等级数字独立成框），
# 且推理时间不变（det/rec 模型输入尺寸主导）。
PLATE_ROI = {"x": 0.0823, "y": 0.885, "w": 0.1354, "h": 0.0556}

FPS = 0.5                # 名牌是常驻 HUD：0.5fps 足够
STILL_DIFF = 3.0         # 帧差低于此值跳过 OCR（画面没变）
MIN_READS = 5            # 主名至少出现的读数次数（防单帧噪声成主名）
NAME_SIM = 0.72          # 拼写聚类阈值（LDWMD/LDDWMD/LOWMD 归一簇）
MATCH_SIM = 0.45         # killer 名与主名的匹配下限（低于此=不是同一人）
POV_MIN_HITS = 3         # 连续同名非主名读数 ≥3 次 → 观战他人区间
POV_MAX_GAP = 4.0        # 区间内读数间隔上限（常规 2s 采样下 ≥6s 段可检出；
                         # 停扫模式下动态放宽到 11s 匹配 10s 哨兵间隔）
POV_PAD = 2.0            # 观战区间前后外扩秒数

# 聪明停扫（v0.10 引入，v0.11 默认关闭）：名字信息很快饱和——分批
# OCR，主名一确认（读数达标且占比高）就停止常规采样，剩余帧降为
# 哨兵（每 10s 一帧）只监测观战切换。实测名字不变期间名牌区帧差
# mean 35+（半透明 HUD 后的世界画面剧变），像素比对无法区分换人
# 与背景变化，停扫只能用降频哨兵——代价是观战段检出从 ≥6s 弱化
# 到 ≥30s。v0.11 起默认关闭（smart_stop: false）：OCR 并发池已把
# 全采样成本降到 ~20s，观战检测精度优先。
CONFIRM_BATCH = 16       # 每批 OCR 帧数
CONFIRM_READS = 10       # 主名读数达到此数即确认（停扫条件一）
CONFIRM_RATIO = 0.7      # 主簇占已读数比例（停扫条件二）
SENTINEL_EVERY = 5       # 停扫后每 N 帧取 1 帧哨兵（0.5fps × 5 = 10s 间隔）

# 名牌区会读到的非玩家名词（大厅/英雄选择界面、状态提示）
_NOT_NAME = ("车", "聊天", "英雄", "信息", "铁壁", "威能", "选择", "管理",
             "账号", "退回", "桌面", "竞技", "休闲", "比赛", "生涯", "生涯",
             "战绩", "组队", "好友", "左ALT", "ALT", "F1", "MOUSE", "CTRL",
             "观战", "视角", "回放", "最佳", "精彩")

_LEAD_NUM = re.compile(r"^[\d\s│|.:·+]+")


def _similar(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    import difflib
    return difflib.SequenceMatcher(None, a, b).ratio()


def _norm(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum() or "\u4e00" <= ch <= "\u9fff")


def _is_name(text: str) -> bool:
    """A plausible player-name token from the nameplate OCR."""
    t = str(text).strip()
    if not (3 <= len(t) <= 24):
        return False
    if "|" in t or "→" in t or "➤" in t:
        return False                      # 血量对 / 播报箭头
    if any(w in t.upper() for w in ("ALT", "F1", "MOUSE")):
        return False
    if any(w in t for w in _NOT_NAME):
        return False
    alnum = sum(1 for ch in t if ch.isalnum() or "\u4e00" <= ch <= "\u9fff")
    if alnum / len(t) < 0.8:
        return False                      # "zs4+" 类战斗噪声（真实名几乎纯字母数字）
    digits = sum(1 for ch in t if ch.isdigit())
    if digits / len(t) > 0.4:
        return False                      # 数字为主：等级/血量
    return any("\u4e00" <= ch <= "\u9fff" or ch.isalpha() for ch in t)


def _extract_name(token: str) -> str:
    """Strip the glued level digit ("1LDWMD" / "1 LDWMD") → "LDWMD"."""
    t = _LEAD_NUM.sub("", str(token).strip())
    return t if _is_name(t) else ""


def _frame_names(result) -> list[str]:
    """Name-like tokens in one OCR result (usually 0 or 1)."""
    if result is None or not getattr(result, "txts", None):
        return []
    out: list[str] = []
    for txt in result.txts:
        n = _extract_name(txt)
        if n:
            out.append(n)
    return out


def _vote_player(reads: list[tuple[float, str]]) -> tuple[str, list[str]]:
    """Fuzzy-cluster name reads; return (dominant spelling, cluster names)."""
    if not reads:
        return "", []
    clusters: list[tuple[str, list[tuple[float, str]]]] = []   # (rep, members)
    for t, n in reads:
        nn = _norm(n)
        for i, (rep, members) in enumerate(clusters):
            if _similar(nn, _norm(rep)) >= NAME_SIM:
                members.append((t, n))
                break
        else:
            clusters.append((n, [(t, n)]))
    # 主簇：读数次数最多；并列时取时间跨度更长的
    def _key(c):
        ts = [t for t, _ in c[1]]
        return (len(c[1]), max(ts) - min(ts))
    best = max(clusters, key=_key)
    rep, members = best
    counts: dict[str, int] = {}
    for _, n in members:
        counts[n] = counts.get(n, 0) + 1
    player = max(counts, key=counts.get)
    # 其余簇的全部读数（供他人视角检测用）
    others = [(t, n) for c in clusters for (t, n) in c[1] if c is not best]
    return player, others


def _other_pov_stretches(others: list[tuple[float, str]], player: str,
                         duration: float,
                         max_gap: float = POV_MAX_GAP) -> list[tuple[float, float]]:
    """Continuous stretches showing the same non-owner name → spectate POV."""
    if not others or not player:
        return []
    # 按"展示的名字"聚簇（同一被观战者的拼写变体归一）
    stretches: list[list[tuple[float, str]]] = []
    for t, n in sorted(others):
        if stretches and _similar(_norm(n), _norm(stretches[-1][-1][1])) >= NAME_SIM \
                and t - stretches[-1][-1][0] <= max_gap:
            stretches[-1].append((t, n))
        else:
            stretches.append([(t, n)])
    out: list[tuple[float, float]] = []
    for s in stretches:
        if len(s) < POV_MIN_HITS:
            continue
        lo, hi = s[0][0], s[-1][0]
        out.append((max(0.0, lo - POV_PAD), min(duration, hi + POV_PAD)))
    # 合并相邻
    merged: list[list[float]] = []
    for lo, hi in out:
        if merged and lo <= merged[-1][1] + 1.0:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return [(lo, hi) for lo, hi in merged]


def detect_nameplate(video: str | Path, cfg: dict, meta: dict,
                     start_hint: float | None = None) -> dict:
    """Read the bottom-left nameplate: target user name + POV stretches.

    Returns {"player", "reads", "other_pov", "frames", "ocr_calls"}.
    `player` is '' when no stable name was found (degrade gracefully).

    `start_hint` (seconds, optional): earliest moment the match is live
    (e.g. the first visual recall event - recorded HUD exists only
    in-match). Frames before it are skipped: lobby/heroes-select screens
    carry no nameplate, so this is lossless and saves their OCR cost.
    """
    game = cfg.get("recognizer", {}).get("game", "overwatch")
    if game != "overwatch":
        return {"player": "", "reads": [], "other_pov": [],
                "frames": 0, "ocr_calls": 0}
    try:
        from rapidocr import RapidOCR
        import numpy as np
    except ImportError as exc:
        raise NameplateNotReady(
            f"名牌通道需要 rapidocr（{exc}）。"
            "安装: pip install -r requirements-ocr.txt") from exc

    from .util import even
    from .ocrpool import OcrPool, DEFAULT_WORKERS
    npc = cfg.get("nameplate", {})
    roi = {**PLATE_ROI, **(npc.get("roi") or {})}
    x = even(int(roi["x"] * meta["width"]))
    y = even(int(roi["y"] * meta["height"]))
    w = even(min(int(roi["w"] * meta["width"]), meta["width"] - x))
    h = even(min(int(roi["h"] * meta["height"]), meta["height"] - y))
    fps = float(npc.get("fps", FPS))
    still = float(npc.get("still_diff", STILL_DIFF))
    workers = int(npc.get("workers") or cfg.get("ocr", {}).get("workers", DEFAULT_WORKERS))

    pool = OcrPool({"Global.max_side_len": 480, "Global.text_score": 0.4},
                   workers=workers)

    # 大厅/英雄选择界面没有名牌：从"首个视觉事件-15s"起扫（零漏读）。
    # 实测 3:45 录像前 84s 是大厅，白跑 42 帧 OCR
    skip_before = 0.0
    if start_hint is not None and start_hint > 0:
        skip_before = max(0.0, float(start_hint) - 15.0)
        if skip_before > 0:
            log(f"名牌通道：从 {skip_before:.0f}s 起扫（前段无对局 HUD，跳过）", "nameplate")

    log(f"OW 名牌识别：名字条 ROI x={x} y={y} w={w} h={h} @ {fps}fps（并发 {workers}w）",
        "nameplate")
    frame_size = w * h * 3
    vf = f"fps={fps},crop={w}:{h}:{x}:{y}"
    # -ss 起点快 seek：skip_before 之前的大厅段不解码（零漏读，见上）
    cmd = [ffmpeg_bin(), "-hide_banner", "-loglevel", "error"]
    if skip_before > 1.0:
        cmd += ["-ss", f"{skip_before:.3f}"]
    cmd += ["-i", str(video), "-vf", vf, "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]

    # ---- 阶段一：读帧流（帧差跳过），收集待 OCR 帧 ----
    batch: list[tuple[float, object]] = []      # (t, img)
    idx = 0
    prev = None
    with tempfile.TemporaryFile(mode="w+b") as errfile:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errfile,
                                creationflags=NO_WINDOW)
        assert proc.stdout is not None
        try:
            while True:
                frame = read_exact(proc.stdout, frame_size)
                if len(frame) < frame_size:
                    break
                t = idx / fps + skip_before   # -ss 起点 seek 后流内时间从 0 重算
                idx += 1
                img = np.frombuffer(frame, dtype=np.uint8).reshape(h, w, 3)
                diff = (float(np.abs(img.astype(np.int16)
                                     - prev.astype(np.int16)).mean())
                        if prev is not None else 1e9)
                prev = img
                if diff < still:
                    continue               # 画面没变（名牌常驻）
                batch.append((t, img))
        finally:
            proc.stdout.close()
            rc = proc.wait()
        if rc != 0:
            errfile.seek(0)
            detail = errfile.read().decode("utf-8", "replace").strip()[-800:]
            log(f"名牌通道解码失败: {detail}", "warn")

    # ---- 阶段二：OCR ----
    # 默认（smart_stop=false）：全采样一次性并发 map——OCR 并发池已把
    # 成本降到 ~20s，观战检测精度（2s 采样 × 3 次同名 = ≥6s 段）优先。
    # smart_stop=true：分批 OCR + 主名确认后停扫（省时但观战段检出弱化
    # 到 ≥30s，见常量区说明）。
    smart_stop = bool(npc.get("smart_stop", False))
    reads: list[tuple[float, str]] = []
    ocr_calls = 0
    stopped = False
    if not smart_stop:
        results = pool.map([img for _t, img in batch])
        ocr_calls = len(batch)
        for (t, _img), res in zip(batch, results):
            for n in _frame_names(res):
                reads.append((t, n))
    else:
        i = 0
        while i < len(batch):
            chunk = batch[i:i + CONFIRM_BATCH]
            i += CONFIRM_BATCH
            results = pool.map([img for _t, img in chunk])
            ocr_calls += len(chunk)
            for (t, _img), res in zip(chunk, results):
                for n in _frame_names(res):
                    reads.append((t, n))
            if stopped or len(chunk) < CONFIRM_BATCH:
                break                      # 已停扫（哨兵已在 chunk 里）或帧尽
            # 主名确认判定：读数达量 + 主簇占比高 → 剩余帧降为哨兵
            cand, _ = _vote_player(reads)
            if cand:
                n_hit = sum(1 for _, n in reads
                            if _similar(_norm(n), _norm(cand)) >= NAME_SIM)
                if n_hit >= CONFIRM_READS and n_hit / max(len(reads), 1) >= CONFIRM_RATIO:
                    rest = batch[i:]
                    batch = batch[:i] + rest[::SENTINEL_EVERY]
                    stopped = True
                    log(f"名牌通道：主名「{cand}」已确认（{n_hit} 次读数），"
                        f"停止常规采样，剩余帧降为 {SENTINEL_EVERY / fps:.0f}s 哨兵", "nameplate")

    player, others = _vote_player(reads)
    # 主名稳定性：读数次数不足时不采信（大厅残影/战斗噪声）
    player_reads = sum(1 for _, n in reads if _similar(_norm(n), _norm(player)) >= NAME_SIM)
    if player and player_reads < MIN_READS:
        log(f"名牌通道：候选名「{player}」仅 {player_reads} 次读数（< {MIN_READS}），不采信",
            "nameplate")
        player = ""
    # 停扫模式哨兵 10s 间隔：区间判定上限放宽到 11s（否则哨兵读数必然断开）
    gap = 11.0 if (smart_stop and stopped) else POV_MAX_GAP
    other_pov = _other_pov_stretches(others, player, float(meta["duration"]),
                                     max_gap=gap) if player else []

    if player:
        span = [t for t, n in reads if _similar(_norm(n), _norm(player)) >= NAME_SIM]
        log(f"名牌通道：目标用户「{player}」（{player_reads} 次读数，"
            f"{min(span):.0f}s~{max(span):.0f}s）", "nameplate")
        if other_pov:
            log(f"名牌通道：检测到 {len(other_pov)} 段他人视角区间"
                f"（{' / '.join(f'{lo:.0f}-{hi:.0f}s' for lo, hi in other_pov)}）", "nameplate")
    else:
        log("名牌通道：未读到稳定玩家名（保持原玩家推断逻辑）", "nameplate")

    pool.close()
    return {"player": player, "reads": [{"t": round(t, 1), "name": n} for t, n in reads],
            "other_pov": other_pov, "frames": idx, "ocr_calls": ocr_calls}


def confirm_feed_rows(events: list[dict], player: str) -> int:
    """Upgrade kill-feed rows whose killer IS the target user to confirmed.

    The feed prints EVERYONE's kills, but a row whose killer name matches
    the nameplate name is by definition the recorder's own kill. Used in
    full OCR mode so name-matched rows join the timeline as confirmed
    events. Returns the number of upgraded events.
    """
    upgraded = 0
    for e in events:
        if e.get("confirmed") or e.get("source") != "ocr":
            continue
        killer = str(e.get("killer") or "").strip()
        if killer and _similar(_norm(killer), _norm(player)) >= MATCH_SIM:
            e["confirmed"] = True
            e["player_kill"] = True
            upgraded += 1
    return upgraded


def cross_check_killer(events: list[dict], player: str) -> tuple[int, int]:
    """Nameplate x kill-feed cross-check on confirmed skull events.

    A confirmed skull event carries the killer name read from the feed
    row that appeared right after the skull. When the nameplate channel
    knows the target user, that killer name should match it:
      * match (>= MATCH_SIM)  -> keep confirmed (two independent signals agree)
      * mismatch              -> demote (shape false positive / misread feed)
    Returns (kept, demoted). Events with no killer name are left alone.
    """
    kept = demoted = 0
    for e in events:
        if not e.get("confirmed"):
            continue
        killer = str(e.get("killer") or "").strip()
        if not killer or not player:
            continue
        if _similar(_norm(killer), _norm(player)) >= MATCH_SIM:
            kept += 1
        else:
            e["confirmed"] = False
            e["name_mismatch"] = killer
            demoted += 1
    return kept, demoted
