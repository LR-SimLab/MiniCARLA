"""Stream paired CUDA BEVs to pixel statistics. Never retain borrowed input buffers."""
from __future__ import annotations

import csv
import json
import struct
import zlib
from base64 import b64encode
from html import escape
from pathlib import Path

import numpy as np

from carla_lite.decision import CHANNELS


GROUPS = {
    "道路与标线": (0, 2, 12, *range(20, 33), *range(43, 48)),
    "环境与障碍物": (7, 8, *range(38, 43), 52, 53),
    "交通参与者与运动": (3, 4, 5, 6, 13, 14, 19, 54, 55),
    "车灯与车门": (17, 18, *range(48, 52)),
    "信号与路权": (9, 10, 11, *range(33, 38), *range(56, 60)),
    "历史轨迹": (15, 16, *range(60, 72)),
    "路线与导航": (1, *range(72, 88)),
}
GROUP = {i: name for name, ids in GROUPS.items() for i in ids}
if sorted(i for ids in GROUPS.values() for i in ids) != list(range(len(CHANNELS))):
    raise ValueError("Update the BEV channel groups")
AREA = 128 * 128


def _stats(values, pixels):
    live, mini, union, diff, error = map(int, values)
    return dict(pixels=pixels, live_nonzero=live, mini_nonzero=mini, union=union,
                live_only=union-mini, mini_only=union-live, value_diff=diff-(2*union-live-mini),
                different=diff, mismatch_rate=diff/pixels, mae=error/pixels,
                union_mismatch=diff/union if union else None,
                union_mae=error/union if union else None,
                status="different" if diff else ("equal" if union else "empty"))


def _summary(series, first, width):
    """Sum over pixels and time. Each input row represents one whole frame."""
    result = _stats(series.sum(axis=0), len(series)*AREA*width)
    different = np.flatnonzero(series[:, 3])
    worst = int(series[:, 3].argmax())
    result.update(different_frames=len(different), empty_frames=int((series[:, 2] == 0).sum()),
                  equal_active_frames=int(((series[:, 2] != 0) & (series[:, 3] == 0)).sum()),
                  first_diff=first+int(different[0]) if len(different) else None,
                  worst_frame=first+worst if len(different) else None, worst_diff=int(series[worst, 3]))
    return result


def _csv(path, rows):
    rows = iter(rows)
    first = next(rows)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=first)
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def _png(rgb):
    """Encode a small, filter-free RGB PNG for the offline HTML report."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind+data))

    h, w, _ = rgb.shape
    raw = b"".join(b"\0" + line.tobytes() for line in rgb)
    header = struct.pack(">2I5B", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + b64encode(png).decode("ascii")


def _example(live, mini):
    pair = np.concatenate([live, mini], axis=1)
    nonzero = pair[pair != 0]
    lo, hi = int(nonzero.min()), int(nonzero.max())
    gray = np.where(pair == 0, 0, 85+170*(pair.astype(np.int32)-lo)/max(hi-lo, 1)) if hi > lo else (pair != 0)*240
    views = np.repeat(gray.astype(np.uint8)[:, :, None], 3, axis=2)
    delta = np.zeros((*live.shape, 3), np.uint8)
    delta[(live != 0) & (mini == 0)] = (49, 216, 255)
    delta[(live == 0) & (mini != 0)] = (255, 176, 55)
    delta[(live != 0) & (mini != 0) & (live != mini)] = (254, 87, 152)
    return _png(np.concatenate([views, delta], axis=1))


class Metrics:
    """Frame-major uint8 comparisons for a single route, including the reset frame."""
    def __init__(self, out, title="CARLA 0.9.15 与 Mini CARLA · 88 通道逐帧对照"):
        self.out = Path(out)
        self.title = title
        self.first = None
        self.data = []
        self.worst = {}

    def add(self, i, live, mini):
        if isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) or i < 0:
            raise ValueError("Invalid local frame number")
        i = int(i)
        if self.first is not None and i != self.first+len(self.data):
            raise ValueError("Missing or duplicate local frame")
        for x in (live, mini):
            if not isinstance(x, np.ndarray) or x.shape != (len(CHANNELS), 128, 128) or x.dtype != np.uint8:
                raise ValueError("Expected an 88x128x128 uint8 BEV per environment")
        if self.first is None:
            self.first = i
        delta = np.abs(np.subtract(live, mini, dtype=np.int16))
        def counts(a):
            return np.count_nonzero(a, axis=(1, 2))
        values = np.stack([counts(live), counts(mini), counts(live | mini), counts(delta),
                           delta.sum(axis=(1, 2), dtype=np.int64)], axis=1)
        self.data.append(values)
        for c in np.flatnonzero(values[:, 3]):
            diff = int(values[c, 3])
            if c not in self.worst or self.worst[c][0] < diff:
                self.worst[c] = (diff, i, live[c].copy(), mini[c].copy())

    def finish(self):
        if not self.data:
            raise ValueError("No paired frames")
        self.out.mkdir(parents=True, exist_ok=True)
        series = np.stack(self.data)
        n, width, _ = series.shape
        combined = series.sum(axis=1)
        overall = _summary(combined, self.first, width)
        groups = {label: _summary(series[:, list(ids)].sum(axis=1), self.first, len(ids))
                  for label, ids in GROUPS.items()}
        channels = [dict(channel=c, name=name, group=GROUP[c], **_summary(series[:, c], self.first, 1))
                    for c, name in enumerate(CHANNELS)]
        _csv(self.out/"frame_channels.csv", (
            dict(frame=self.first+j, channel=c, name=name, group=GROUP[c], **_stats(series[j, c], AREA))
            for j in range(n) for c, name in enumerate(CHANNELS)))
        _csv(self.out/"frames.csv", (dict(frame=self.first+j, **_stats(v, AREA*width))
                                    for j, v in enumerate(combined)))
        _csv(self.out/"channels.csv", channels)
        _csv(self.out/"groups.csv", (dict(group=g, **v) for g, v in groups.items()))
        shown = []
        for ids in GROUPS.values():
            c = max(ids, key=lambda k: channels[k]["worst_diff"])
            if c in self.worst:
                shown.append(c)
        for c in (4, 17, 16, 13, 14, 0, 9, 11, 52):
            if c in self.worst and c not in shown and len(shown) < 10:
                shown.append(c)
        examples = [dict(channel=c, name=CHANNELS[c], frame=self.worst[c][1],
                         different=self.worst[c][0]) for c in shown]
        result = dict(frames=n, first_frame=self.first, last_frame=self.first+n-1, overall=overall,
                      groups=groups, channels=channels, examples=examples)
        (self.out/"metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
                                             encoding="utf8")
        (self.out/"performance.html").write_text(self._html(result), encoding="utf8")
        return result

    def _html(self, result):
        stats = result["overall"]
        def pct(v):
            return "—" if v is None else f"{v:.4%}"
        def fmt(v):
            return "—" if v is None else str(v)
        names = {"empty": "均为空", "equal": "非空一致", "different": "有差异"}
        def table(rows):
            lines = ["<div class=scroll><table><thead><tr>"]
            headers = ("图层", "状态", "差异帧", "首差帧", "最多差异帧", "非零并集", "并集差异率",
                       "仅原版", "仅 Mini", "均有值但不同", "全图 MAE")
            lines.extend(f"<th>{h}</th>" for h in headers)
            lines.append("</tr></thead><tbody>")
            for label, row in rows:
                values = [label, names[row["status"]], row["different_frames"], fmt(row["first_diff"]),
                          fmt(row["worst_frame"]), f'{row["union"]:,}', pct(row["union_mismatch"]),
                          f'{row["live_only"]:,}', f'{row["mini_only"]:,}', f'{row["value_diff"]:,}',
                          f'{row["mae"]:.5f}']
                lines.append(f'<tr class="{row["status"]}">'+"".join(
                    f"<td>{escape(str(x))}</td>" for x in values)+"</tr>")
            return "".join(lines)+"</tbody></table></div>"

        title = escape(self.title)
        tally = {k: sum(r["status"] == k for r in result["channels"]) for k in names}
        html = ["""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><style>
*{box-sizing:border-box}body{max-width:1360px;margin:2em auto;padding:0 2%;font:15px/1.65 system-ui,sans-serif;color:#153849}
h1{border-top:6px solid #147166;padding-top:12px}h2{margin:2em 0 .5em}p{color:#395563}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{white-space:nowrap;text-align:right;font-size:14px;border-bottom:1px solid #d7e3e8;padding:6px}
td:first-child,th:first-child{text-align:left}.scroll{overflow:auto;max-height:76vh}th{position:sticky;top:0;background:#153849;color:white}
.empty{color:#6c8089}.different td:nth-child(2){color:#ad4212;font-weight:bold}.equal td:nth-child(2){color:#147166}
tbody tr:hover{background:#eef5f6}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,490px),1fr));gap:1em}
figure{background:#132832;color:white;margin:0;padding:1em;border-radius:8px;break-inside:avoid}img{width:100%;image-rendering:pixelated}
figcaption{display:flex;margin:.6em 0}span{text-align:center;flex:1}code{color:#146356}a{color:#147166}
@media print{.scroll{overflow:visible;max-height:none}td,th{font-size:9px;padding:2px}}
</style>""", f"<title>{title}</title><h1>{title}</h1>",
            f'<p>配对帧 {result["first_frame"]}–{result["last_frame"]}，共 {result["frames"]} 帧。'
            f'每帧 88 × 128 × 128 个字节。发生差异 {stats["different_frames"]} 帧，首次差异帧 {fmt(stats["first_diff"])}。</p>',
            f'<h2>{tally["different"]} 层有差异 · {tally["equal"]} 层非空一致 · {tally["empty"]} 层均为空</h2>',
            f'<p>非零并集内差异率 <strong>{pct(stats["union_mismatch"])}</strong>，'
            f'全图差异率 {pct(stats["mismatch_rate"])}，全图平均绝对误差 {stats["mae"]:.5f}。'
            '按帧、通道和像素累计，非零并集包含任一端有值的位置。两端都为空时并集差异率记作 —。'
            'MAE 使用 0–255 编码值。最多差异帧按不同像素数选择，平局取首帧。图层差异可能包含自车位姿偏移。</p>',
            '<p><a href="frames.csv">逐帧 CSV</a> · <a href="frame_channels.csv">逐帧逐层 CSV</a> · '
            '<a href="channels.csv">通道 CSV</a> · <a href="groups.csv">分组 CSV</a> · <a href="metrics.json">JSON</a></p>',
            table(result["groups"].items())]
        if result["examples"]:
            html.extend(["<h2>代表图层的最大差异帧</h2>",
                         "<p>两端共用同一灰度范围。差异图中蓝色为仅原版，橙色为仅 Mini，粉色为双方均有值但数值不同。"
                         "黑色表示一致。每个分组选一层差异像素最多的样本，并补充部分动态及信号层。</p><div class=grid>"])
            for item in result["examples"]:
                c = item["channel"]
                diff, frame, live, mini = self.worst[c]
                html.append(f'<figure><b>{c} · {escape(CHANNELS[c])}</b>　帧 {frame}　差异 {diff:,} 像素'
                            f'<figcaption><span>CARLA 0.9.15</span><span>Mini CARLA</span><span>差异</span></figcaption>'
                            f'<img src="{_example(live, mini)}" alt="{escape(CHANNELS[c])} 在帧 {frame} 的对照"></figure>')
            html.append("</div>")
        order = sorted(result["channels"], key=lambda r: (-r["different"], -r["union"]))
        html.extend(["<h2>全部图层 · 按差异像素总数排序</h2>",
                     table((f'{r["channel"]:02d} · {r["name"]}', r) for r in order), "</html>"])
        return "\n".join(html)
