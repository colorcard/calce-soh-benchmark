"""Render report-width Chinese figures, with captions supplied by LaTeX."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager as fonts, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import numpy as np

import plot_calce_story as story
from plot_calce_formal_comparison import load_predictions

ROOT = story.ROOT
OUT = ROOT / "figures/calce_report_cn"
INK = "#283343"
GRID = "#DFE5EB"
NEUTRAL = "#64758A"
NAVY = "#27496E"
TEAL = "#14736A"
RUST = "#A64D30"
BATTERIES = tuple(f"CS2_{index}" for index in range(35, 39))
BAT_COLORS = (NAVY, RUST, TEAL, "#725583")
SHAPES = ("o", "s", "^", "D")
ACCENT = {"mlp_all10": TEAL, "qwen3_all10": RUST, "xgboost": NAVY}
DISPLAY = {"mlp_all10": "MLP all10", "qwen3_all10": "Qwen3 all10", "xgboost": "XGBoost"}


def select_fonts(song_path, cache):
    if song_path is not None:
        if song_path.suffix.lower() == ".ttc":
            from fontTools.ttLib import TTCollection

            with TTCollection(song_path) as collection:
                extracted = {}
                for font in collection.fonts:
                    weight = font["name"].getDebugName(2)
                    if font["name"].getDebugName(1) == "Songti SC" and weight in ("Regular", "Bold"):
                        path = cache / f"SongtiSC-{weight}.ttf"
                        font.save(path)
                        extracted[weight] = path
                if not extracted:
                    raise ValueError("Select a single-face font file or the Songti SC collection.")
                song_path = extracted["Regular"]
        fonts.fontManager.addfont(str(song_path))
        song = fonts.FontProperties(fname=song_path).get_name()
        bold = song_path.with_name(song_path.name.replace("Regular", "Bold"))
        if bold != song_path and bold.is_file():
            fonts.fontManager.addfont(str(bold))
    else:
        available = {font.name for font in fonts.fontManager.ttflist}
        song = next((font for font in ("SimSun", "Songti SC", "FandolSong") if font in available), None)
        if song is None:
            raise ValueError("Specify the path to a Song-family font using --song-font.")
    fonts.findfont("Times New Roman", fallback_to_default=False)
    return ["Times New Roman", song]


def canvas(ncols, *, height=2.75, left=.105, right=.972, bottom=.20, top=.79, spacing=.31):
    fig, axes = plt.subplots(1, ncols, figsize=(7.24, height), squeeze=False)
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top, wspace=spacing)
    return fig, axes[0]


def label(ax, letter, text):
    ax.set_title(f"{letter}  {text}", loc="left", fontsize=9.7, fontweight="bold", pad=6)
    ax.set_axisbelow(True)


def shared_key(fig, handles, *, y=.976, left=.10, ncols=None):
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(left, y), ncols=ncols or len(handles),
               frameon=False, fontsize=8.25, columnspacing=1.35, borderaxespad=0, handlelength=1.7,
               handletextpad=.5)


def battery_key(lines=False):
    return [Line2D([], [], color=color, marker=mark if not lines else None, markersize=4,
                   linestyle="-" if lines else "none", label=battery)
            for battery, color, mark in zip(BATTERIES, BAT_COLORS, SHAPES, strict=True)]


def visual_grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=.6)


def cohort(manifest, cycles, valid):
    traces, bands = defaultdict(list), defaultdict(Counter)
    for row in cycles:
        y = float(row["soh_pct"]) if row["soh_pct"] else np.nan
        traces[row["battery_id"]].append((int(row["battery_cycle"]), y))
    for row in valid:
        k = int(np.searchsorted((40, 60, 80), float(row["soh_pct"]), side="right"))
        bands[row["battery_id"]][k] += 1
    counts = manifest["counts"]
    assert {k: sum(v.values()) for k, v in bands.items()} == counts["modeling_samples_by_battery"]
    assert sum(np.isfinite(y) for rows in traces.values() for _, y in rows) == counts["valid_soh_labels"]
    fig, (a, b) = canvas(2, height=2.82, left=.10, spacing=.28, top=.79)
    label(a, "a", "容量衰减轨迹")
    for color, battery in zip(BAT_COLORS, BATTERIES, strict=True):
        a.plot(*zip(*traces[battery], strict=True), color=color, linewidth=.82)
    a.axhline(40, color="#9B806F", linewidth=.65, linestyle=(0, (4, 3)), zorder=0)
    a.set(xlabel="电池内循环编号", ylabel="实测 SOH（%）", xlim=(0, 1080),
          xticks=(0, 250, 500, 750, 1000), yticks=(20, 40, 60, 80, 100), ylim=(8, 105))
    visual_grid(a)
    shared_key(fig, battery_key(lines=True), left=.10, ncols=4)
    label(b, "b", "建模样本的 SOH 分布")
    shades = ("#A64532", "#E7AF84", "#91A7BF", "#365777")
    base = np.zeros(4)
    for k, color in enumerate(shades):
        nums = np.array([bands[battery][k] for battery in BATTERIES])
        b.barh(range(4), nums, left=base, height=.53, color=color)
        for j, (width, start) in enumerate(zip(nums, base, strict=True)):
            b.text(start+width/2, j, str(width), va="center", ha="center", fontsize=7.0,
                   color="white" if k in (0, 3) else INK)
        base += nums
    b.set(xlabel="建模循环数（条）", yticks=range(4), yticklabels=BATTERIES, ylim=(3.55,-.55),
          xlim=(0, 1060), xticks=(0, 250, 500, 750, 1000))
    labels = ("<40%", "40–<60%", "60–<80%", "≥80%")
    fig.legend(handles=[Patch(facecolor=c, label=n) for c, n in zip(shades, labels, strict=True)],
               loc="upper right", bbox_to_anchor=(.972,.976), ncols=4, frameon=False,
               borderaxespad=0, fontsize=7.5, columnspacing=.8, handlelength=1.1, handletextpad=.35)
    return fig


def workflow(manifest, protocol):
    c = manifest["counts"]
    fold = protocol["folds"][0]
    fig = plt.figure(figsize=(7.24, 3.12))
    ax = fig.add_axes((.045,.055,.91,.89), xlim=(0, 100), ylim=(0, 100))
    ax.set_axis_off()
    steps = (("工作簿去重", f"{c['original_workbooks']} → {c['unique_workbooks']} 个"),
             ("容量标签核验", f"{c['deduplicated_cycles']:,} → {c['valid_soh_labels']:,} 条"),
             ("冻结建模样本", f"{c['modeling_samples']:,} 条"),
             ("留一电池测试", "4 个外层折"))
    ax.text(0, 96, "a  数据处理", fontsize=10, fontweight="bold")
    for i, (name, value) in enumerate(steps):
        x = 25.6*i
        patch = FancyBboxPatch((x, 66), 22.9, 23, boxstyle="round,pad=.25,rounding_size=1.2",
                               edgecolor="#B9C9D8", linewidth=.7,
                               facecolor="#E5F0ED" if i == 3 else "#F4F7FA")
        ax.add_patch(patch)
        ax.text(x+2, 80.7, name, fontsize=8.6, fontweight="bold", va="center")
        ax.text(x+2, 72.8, value, fontsize=8.2, va="center")
        if i < 3:
            ax.add_patch(FancyArrowPatch((x+23.6,77.5),(x+25.3,77.5), arrowstyle="-|>",
                                         mutation_scale=8, linewidth=.65, color=NEUTRAL))
    ax.text(0, 54.5, "b  外层折示例", fontsize=10, fontweight="bold")
    matrix_x = (16.0, 36.5, 57.0, 77.5)
    for x, name in zip(matrix_x, BATTERIES, strict=True):
        ax.text(x+10, 45.5, name, fontsize=8.4, ha="center")
    palette = {"训练": ("#E6EEF7", NAVY), "验证": ("#F8E8D9", RUST),
               "重训": ("#DDEEE9", TEAL), "测试": (NAVY, "white"), "留出": ("#F3F3F3", NEUTRAL)}
    for i, split in enumerate((*fold["inner_folds"], None)):
        y = 33.5-i*9.7
        ax.text(0, y+3.9, f"内层 {i+1}" if split else "外层", va="center", fontsize=8.6)
        for x, b in zip(matrix_x, BATTERIES, strict=True):
            if split is None:
                key = "测试" if b == fold["test"] else "重训"
            else:
                key = "留出" if b == fold["test"] else "验证" if b == split["validation"] else "训练"
                assert key != "训练" or b in split["train"]
            background, text = palette[key]
            ax.add_patch(Rectangle((x, y), 19.2, 7.7, linewidth=0, facecolor=background))
            ax.text(x+9.6, y+3.85, key, ha="center", va="center", fontsize=8.25, color=text)
    return fig


def features(valid):
    keys = ("cc_time_s", "cv_time_s", "cc_energy_wh", "soh_pct")
    labels = ("恒流时间", "恒压时间", "恒流能量", "SOH")
    xy = np.array([[float(row[key]) for key in keys] for row in valid])
    cells = np.array([row["battery_id"] for row in valid])
    corr = np.corrcoef(xy, rowvar=False)
    fig, (a, b) = canvas(2, height=2.68, left=.12, spacing=.33, top=.79)
    label(a, "a", "皮尔逊相关系数")
    a.imshow(corr, vmin=-1, vmax=1, cmap="RdBu", interpolation="nearest", aspect="auto")
    a.set(xticks=range(4), yticks=range(4), xticklabels=labels, yticklabels=labels)
    a.tick_params(length=0)
    a.spines[:].set_visible(False)
    for row, col in np.ndindex(corr.shape):
        value = corr[row,col]
        a.text(col, row, f"{value:.5f}" if {col,row} == {0,2} else f"{value:.3f}", ha="center",
               va="center", color="white" if abs(value)>.59 else INK, fontsize=8.1)
    label(b, "b", "恒流时间与恒流能量")
    for battery,color,marker in zip(BATTERIES, BAT_COLORS, SHAPES, strict=True):
        mask = cells == battery
        b.scatter(xy[mask,0], xy[mask,2], s=5.5, color=color, marker=marker,
                  alpha=.40, linewidths=0, rasterized=True)
    b.set(xlabel="恒流充电时间（s）", ylabel="恒流充电能量（Wh）", xticks=(0,2000,4000,6000))
    visual_grid(b)
    shared_key(fig,battery_key(),left=.12)
    return fig


def tuning():
    records = defaultdict(list)
    for row in story.read_csv(story.QWEN/"inner_results.csv"):
        records[row["features"],row["method"],int(row["epoch"]),row["outer_test"]].append(float(row["mae_pp"]))
    assert len(records)==48 and all(len(values)==3 for values in records.values())
    methods = (("lora","BF16 LoRA",NAVY,"o"),("qlora","4 位 QLoRA",RUST,"s"))
    fig, axes = canvas(2, height=2.66, left=.12, spacing=.20)
    epochs = np.array([1,3,5])
    for ax, tag, feature in zip(axes,"ab",("core3","all10"),strict=True):
        label(ax,tag,feature)
        for method, _, color, marker in methods:
            across = [[mean(records[feature,method,epoch,b]) for b in BATTERIES] for epoch in epochs]
            ax.fill_between(epochs,np.min(across,axis=1),np.max(across,axis=1),color=color,alpha=.105,linewidth=0)
            ax.plot(epochs,np.mean(across,axis=1),color=color,marker=marker,linewidth=1.2,markersize=4.2)
        ax.set(xlabel="训练轮数",xticks=epochs,xlim=(.7,5.3),ylim=(.85,2.0),
               yticks=(1.0,1.25,1.5,1.75,2.0))
        visual_grid(ax)
    axes[0].set_ylabel("验证 MAE（SOH 百分点）")
    axes[1].tick_params(labelleft=False)
    shared_key(fig,[Line2D([],[],color=color,marker=marker,markersize=4,label=name)
                    for _,name,color,marker in methods],left=.12)
    return fig


def model_comparison(scores):
    choices = {**DISPLAY, "mlp_core3":"MLP core3","qwen3_core3":"Qwen3 core3",
               "linear_regression":"线性回归","random_forest":"随机森林"}
    ordered = sorted(choices,key=lambda m:float(scores[m,"pooled","all"]["mae_pp"]))
    fig, axes = canvas(2,height=2.94,left=.16,spacing=.18)
    for ax,tag,field,title,limit in zip(axes,"ab",("mae_pp","rmse_pp"),("MAE","RMSE"),(1.83,5.2),strict=True):
        label(ax,tag,title)
        for i, model in enumerate(ordered):
            pooled = scores[model,"pooled","all"]
            parts = [scores[model,cell,"all"] for cell in BATTERIES]
            assert sum(int(part["n"]) for part in parts) == int(pooled["n"])
            values = [float(row[field]) for row in parts]
            ax.hlines(i,min(values),max(values),color="#AEB9C5",linewidth=1.05,zorder=2)
            ax.scatter(values,[i]*4,s=15,facecolors="white",edgecolors=NEUTRAL,linewidths=.65,zorder=3)
            color = TEAL if model.startswith("mlp") else RUST if model.startswith("qwen") else NAVY
            ax.scatter(float(pooled[field]),i,marker="D",s=25,color=color,zorder=4,linewidths=0)
        ax.set(xlim=(0,limit),ylim=(6.55,-.55),xlabel="误差（SOH 百分点）",yticks=range(7))
        ax.set_yticklabels([choices[model] for model in ordered] if tag=="a" else [""]*7)
        visual_grid(ax,axis="x")
    shared_key(fig,[Line2D([],[],marker="D",linestyle="none",color=INK,markersize=4.5,label="合并全部循环"),
                    Line2D([],[],marker="o",linestyle="none",markerfacecolor="white",markeredgecolor=NEUTRAL,
                           markersize=4.5,label="单块测试电池")],left=.16)
    return fig


def parity():
    truth, values = load_predictions()
    fig, axes = canvas(3,height=2.63,left=.10,bottom=.20,spacing=.15)
    endpoints = [v for rows in values.values() for pair in rows.values() for v in pair]
    assert 0 < min(endpoints) and max(endpoints) < 112
    for ax,tag,(name,rows) in zip(axes,"abc",values.items(),strict=True):
        label(ax,tag,name)
        ax.plot((0,112),(0,112),linestyle=(0,(4,3)),color="#7C8998",linewidth=.7)
        for battery,color,marker in zip(BATTERIES,BAT_COLORS,SHAPES,strict=True):
            group = [pair for cycle,pair in rows.items() if truth[cycle][0] == battery]
            ax.scatter(*zip(*group,strict=True),color=color,marker=marker,alpha=.34,s=5.2,
                       linewidths=0,rasterized=True)
        ax.set(xlim=(0,112),ylim=(0,112),xticks=(0,25,50,75,100),yticks=(0,25,50,75,100),
               xlabel="实测 SOH（%）",aspect="equal")
        visual_grid(ax)
    axes[0].set_ylabel("预测 SOH（%）")
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    key = battery_key()
    key.append(Line2D([],[],linestyle=(0,(4,3)),color="#7C8998",label="实测值等于预测值"))
    shared_key(fig,key,left=.10)
    return fig


def costs(scores):
    blocks = story.read_json(story.AUDIT/"latency.json")["folds"]
    fig,(a,b) = canvas(2,height=2.81,left=.13,spacing=.40)
    label(a,"a","精度与单样本延迟")
    label(b,"b","四折外层重训时间")
    for k,(feature,mark) in enumerate((("core3","o"),("all10","D"))):
        for j,(family,model,color) in enumerate((("mlp","mlp",TEAL),("qwen","qwen3",RUST))):
            folds = [f for f in blocks if f["feature_set"] == feature]
            assert len(folds)==4
            measurements = [v["ms"] for row in folds for v in row[f"{family}_inference"]]
            assert len(measurements)==384
            latency = median(measurements)
            duration = sum(f[f"{family}_refit_seconds"] for f in folds)
            error = float(scores[f"{model}_{feature}","pooled","all"]["mae_pp"])
            a.scatter(latency,error,marker=mark,color=color,s=30,zorder=3,linewidths=0)
            y = k + (-.15 if j == 0 else .15)
            b.barh(y,duration-1,left=1,color=color,height=.22)
            b.scatter(duration,y,marker=mark,s=15,color=color,zorder=3,linewidths=0)
    a.set(xscale="log", xlim=(.07,550), xlabel="推理延迟中位数（ms）", ylabel="整体 MAE（SOH 百分点）",
          ylim=(.57,1.00), yticks=(.6,.7,.8,.9,1.0))
    b.set(xscale="log",xlim=(1,6000),xlabel="重训时间（s）",yticks=(0,1),
          yticklabels=("core3","all10"),ylim=(1.55,-.55))
    visual_grid(a)
    visual_grid(b,axis="x")
    shared_key(fig,[Patch(facecolor=TEAL,label="MLP（CPU）"),Patch(facecolor=RUST,label="Qwen3（GPU）"),
                    Line2D([],[],marker="o",linestyle="none",color=INK,markersize=4,label="core3"),
                    Line2D([],[],marker="D",linestyle="none",color=INK,markersize=4,label="all10")],left=.13)
    return fig


def low_soh(scores):
    fig,axes = canvas(2,height=2.76,left=.12,bottom=.23,spacing=.25)
    groups = tuple(f"lt_{n}" for n in (80,60,40))
    markers = ("o","s","^")
    for ax,tag,metric,title in zip(axes,"ab",("mae_pp","rmse_pp"),("MAE","RMSE"),strict=True):
        label(ax,tag,title)
        for (model,color),mark in zip(ACCENT.items(),markers,strict=True):
            rows = [scores[model,"pooled",level] for level in groups]
            assert [int(row["n"]) for row in rows]==[1625,763,368]
            ax.plot(range(3),[float(row[metric]) for row in rows],color=color,marker=mark,
                    markersize=4.7,linewidth=1.12)
        ax.set(xticks=range(3),xticklabels=("<80%\n1,625 条","<60%\n763 条","<40%\n368 条"),
               xlim=(-.2,2.2),xlabel="真实 SOH 阈值",ylabel="误差（SOH 百分点）")
        ax.set_ylim((.55,1.72) if metric=="mae_pp" else (1.2,4.35))
        visual_grid(ax)
    shared_key(fig,[Line2D([],[],color=color,marker=mark,markersize=4.4,label=DISPLAY[model])
                    for (model,color),mark in zip(ACCENT.items(),markers,strict=True)],left=.12)
    return fig


def boundaries():
    stats = {(r["model"],r["group"]):r for r in story.read_csv(story.AUDIT/"error_groups.csv")}
    first = int(stats["mlp_all10","first"]["n"])
    total = int(stats["mlp_all10","all"]["n"])
    fig,(a,b) = canvas(2,height=2.76,left=.15,bottom=.23,spacing=.35)
    label(a,"a","首循环占比")
    a.set_axisbelow(True)
    entries = [("建模样本",100*first/total)] + [(DISPLAY[m],float(stats[m,"first"]["share_of_model_squared_error_pct"])) for m in ACCENT]
    for y,(_,value) in enumerate(entries):
        a.barh(y,100,color="#E8EDF1",height=.48)
        a.barh(y,value,color=INK if y==0 else tuple(ACCENT.values())[y-1],height=.48)
        a.text(102,y,f"{value:.1f}%",ha="left",va="center",fontsize=7.7)
    a.set(xlabel="占比（%）",xlim=(0,119),xticks=(0,25,50,75,100),yticks=range(4),
          yticklabels=[r[0] for r in entries],ylim=(3.6,-.6))
    label(b,"b","SOH 低于 40% 的 RMSE")
    groups = ("severe","severe_first","severe_nonfirst")
    for model,marker,delta in zip(ACCENT,("o","s","^"),(-.13,0,.13),strict=True):
        y = [float(stats[model,group]["rmse_pp"]) for group in groups]
        b.scatter(np.arange(3)+delta,y,s=30,color=ACCENT[model],marker=marker,linewidths=0,zorder=3)
    b.set(yscale="log",ylim=(.85,42),ylabel="RMSE（SOH 百分点）",xlim=(-.35,2.35),
          xticks=range(3),xticklabels=("全部\n368 条","首循环\n4 条","非首循环\n364 条"))
    b.yaxis.set_major_locator(FixedLocator((1,2,5,10,20,40)))
    b.yaxis.set_major_formatter(FuncFormatter(lambda value,_:f"{value:g}"))
    b.yaxis.set_minor_formatter(NullFormatter())
    visual_grid(b)
    shared_key(fig,[Line2D([],[],linestyle="none",marker=mark,markersize=4.6,color=color,label=DISPLAY[model])
                    for (model,color),mark in zip(ACCENT.items(),("o","s","^"),strict=True)],left=.15)
    return fig


def case():
    keys=story.CASES
    records=story.read_csv(story.DEFAULT_OUTPUT/"06_case_CV_source.csv")
    raws=defaultdict(list)
    for row in records:
        raws[row["cycle_id"]].append((float(row["time_s"]),float(row["current_a"])))
    steps={r["cycle_id"]:r for r in story.read_csv(story.AUDIT/"raw_cycle_steps.csv") if r["step"]=="4"}
    for key in keys:
        assert len(raws[key])==int(steps[key]["points"])
        assert raws[key][-1]==(float(steps[key]["last_step_time_s"]),float(steps[key]["last_current_a"]))
        assert all(b[0]>a[0] for a,b in zip(raws[key],raws[key][1:]))
    focus=next(r for r in story.read_csv(story.AUDIT/"case_cycles.csv") if r["cycle_id"]=="CS2_36-0927")
    fig,(a,b,c)=canvas(3,height=2.78,left=.088,bottom=.21,spacing=.38)
    trace=(("前一循环 0926",NAVY,"o"),("首循环 0927",RUST,"s"),("后一循环 0928",TEAL,"^"))
    for ax,tag,title,limit in ((a,"a","恒压充电全程",3550),(b,"b","前 420 秒放大",420)):
        label(ax,tag,title)
        for key,(_,color,mark) in zip(keys,trace,strict=True):
            times,curr=zip(*raws[key],strict=True)
            ax.plot(times,curr,color=color,marker=mark,markersize=2.6 if tag=="a" else 3.2,linewidth=1.05)
        ax.axhline(0,color="#9DA7AF",linewidth=.6,linestyle=(0,(3,3)))
        ax.set(xlabel="步内时间（s）",xlim=(0,limit),ylim=(-.81,1.13),yticks=(-.5,0,.5,1))
        visual_grid(ax)
    a.set_ylabel("电流（A）")
    b.tick_params(labelleft=False)
    t,i=raws[keys[1]][-1]
    b.text(t-12,i-.01,f"{i:.3f} A",va="center",ha="right",fontsize=7.6,color=RUST)
    label(c,"c","实测与预测 SOH")
    comparison=[("实测",float(focus["soh_pct"]),INK)]
    comparison.extend((DISPLAY[k], float(focus[f"pred_{k}"]),ACCENT[k]) for k in ACCENT)
    real=comparison[0][1]
    for y,(name,value,color) in enumerate(comparison):
        c.hlines(y,min(real,value),max(real,value),linewidth=.9,color="#B4BFCB")
        c.scatter(value,y,s=22,color=color,linewidths=0,zorder=3)
        c.text(2,y-.26,name,fontsize=7.3,va="center",ha="left")
        c.text(102,y,f"{value:.2f}",fontsize=7.8,va="center",ha="right",color=color)
    c.set(xlabel="SOH（%）",xlim=(0,108),xticks=(0,25,50,75,100),
          ylim=(3.6,-.6),yticks=())
    c.spines["left"].set_visible(False)
    shared_key(fig,[Line2D([],[],color=color,marker=mark,markersize=4.2,label=name)
                    for name,color,mark in trace],left=.088)
    return fig


def render(args, family):
    plt.rcParams.update({
        "font.family": family, "font.size": 8.45, "mathtext.fontset": "stix",
        "pdf.fonttype": 42, "svg.fonttype": "none", "axes.spines.right": False,
        "axes.spines.top": False, "axes.linewidth": .75, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 3,
        "ytick.major.size": 3, "text.color": INK, "savefig.facecolor": "white",
    })
    args.output.mkdir(parents=True, exist_ok=True)
    snapshot = story.DEFAULT_SNAPSHOT
    _, _, manifest = story.load_snapshot(snapshot)
    valid = story.read_csv(snapshot/"features.csv")
    scores = story.comparisons()
    figures = (
        ("00_cohort",cohort(manifest,story.read_csv(snapshot/"cycles.csv"),valid)),
        ("01_workflow",workflow(manifest,story.read_json(snapshot/"protocol.json"))),
        ("02_inner_validation",tuning()),("03_accuracy_cost",costs(scores)),
        ("04_low_soh",low_soh(scores)),("05_workbook_boundaries",boundaries()),
        ("06_case_CS2_36_0927",case()),("07_all_models_by_battery",model_comparison(scores)),
        ("08_formal_predictions",parity()),("09_feature_structure",features(valid)),
    )
    for name,fig in figures:
        stem=args.output/name
        if args.audit_alignment and len(fig.axes)>1:
            from audit_panel_alignment import require_matplotlib_panel_alignment
            require_matplotlib_panel_alignment(fig,json_out=stem.with_suffix(".alignment.json"),strict=True)
        fig.savefig(stem.with_suffix(".pdf"),dpi=400)
        fig.savefig(stem.with_suffix(".svg"),dpi=400)
        fig.savefig(stem.with_suffix(".png"),dpi=450)
        plt.close(fig)
    print(f"Rendered {len(figures)} report-width figures using {' + '.join(family)}.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--song-font",type=Path,help="Song-family font file or macOS Songti.ttc.")
    parser.add_argument("--audit-alignment",action="store_true",help="Requires the panel auditor on PYTHONPATH.")
    args=parser.parse_args()
    with TemporaryDirectory(prefix="calce-song-font-") as cache:
        render(args,select_fonts(args.song_font,Path(cache)))


if __name__ == "__main__":
    main()
