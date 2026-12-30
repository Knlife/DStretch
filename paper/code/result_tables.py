"""Build the paired acceptance and depth tables from unrounded aggregate rows."""

import csv
from pathlib import Path


CODE = Path(__file__).resolve().parent
TABLE = CODE.parent / "table"
MODELS = {"spark-4b": "DSpark 4B", "spark-8b": "DSpark 8B",
          "b7-4b": "DFlash 4B", "b7-8b": "DFlash 8B"}
ARMS = ("plain7", "layer0_7", "chain7")


def load(name):
    with (CODE / f"{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


def best_cell(value, maximum, precision=3):
    text = f"{value:.{precision}f}"
    return rf"\best{{{text}}}" if value == maximum else text


def mask_sweep():
    data = load("mask-sweep")
    sweep = {(row["model"], row["layout"], int(row["extra"])): float(row["tau_round"]) for row in data}
    assert len(sweep) == len(data) == len(MODELS) * 4 * 8
    return sweep


def main_results():
    data = load("main-results")
    sweep = mask_sweep()
    assert [row["model"] for row in data] == list(MODELS)
    lines = [
        r"\begin{table}[t]",
        r"  \centering",
        r"  \small",
        r"  \begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l@{}l@{}c@{}c@{}c@{}}",
        r"    \toprule",
        r"    Target & Drafter & Native & Naive & DStretch \\",
        r"    \midrule",
    ]
    for size in ("4B", "8B"):
        if size == "8B":
            lines.append(r"    \midrule")
        target = rf"\multirow{{2}}{{*}}{{Qwen3-{size}}}"
        for row in data:
            drafter, suffix = MODELS[row["model"]].split()
            if size != suffix:
                continue
            model = row["model"]
            native, extended, gain = (float(row[key]) for key in ("native", "extended", "gain"))
            naive = sweep[model, "plain", 7]
            assert sweep[model, "plain", 0] == sweep[model, "causal", 0] == native
            assert sweep[model, "causal", 7] == extended
            assert abs(100 * (extended / native - 1) - gain) < 1e-10
            assert extended > max(native, naive)
            lines.append(rf"    {target} & {drafter} & {native:.3f} & {naive:.3f} & \textbf{{{extended:.3f}}} \\")
            target = ""
    lines.extend([
        r"    \bottomrule",
        r"  \end{tabular*}",
        r"  \caption{Mean acceptance length with 7 proposals for Native and 14 for Naive (fully bidirectional) and DStretch.}",
        r"  \label{tab:main-results}",
        r"\end{table}",
    ])
    return lines


def depth_results():
    data = load("protection-depth")
    records = {(row["model"], row["arm"]): row for row in data}
    assert len(records) == len(data) == len(MODELS) * len(ARMS)
    lines = [
        r"\begin{table}[!htb]",
        r"  \centering",
        r"  \small",
        r"  \begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrr}",
        r"    \toprule",
        r"    Drafter / target & None & First & All \\",
    ]
    for metric, heading in (("retention", r"Native prefix retention (\%)"), ("tau", "Acceptance length")):
        lines.extend([r"    \midrule", rf"    \multicolumn{{4}}{{c}}{{\emph{{{heading}}}}} \\"])
        for model, label in MODELS.items():
            cells = [records[model, arm] for arm in ARMS]
            assert len({row["eligible"] for row in cells}) == 1
            precision = 2 if metric == "retention" else 3
            scores = [float(row[metric]) for row in cells]
            maximum = max(scores)
            values = [best_cell(score, maximum, precision) for score in scores]
            lines.append("    " + " & ".join([label, *values]) + r" \\")
    lines.extend([
        r"    \bottomrule",
        r"  \end{tabular*}",
        r"  \caption{Protection depth with a bidirectional extension. The columns indicate which layers hide "
        r"added keys from native queries. Retention pools starts with seven native matches across domains. "
        r"Acceptance length weights domains equally. Shading marks the highest value in each row.}",
        r"  \label{tab:depth}",
        r"\end{table}",
    ])
    return lines


def mask_rows():
    labels = {"plain": "Bidirectional Block", "chain": "Bidirectional Extension",
              "causal": "DStretch", "fullcausal": "Causal Block"}
    sweep = mask_sweep()
    for model, name in MODELS.items():
        for layout, label in labels.items():
            yield name, label, [sweep[model, layout, extra] for extra in range(8)]


def mask_results():
    lines = [
        r"\begin{table*}[t]",
        r"  \centering",
        r"  \small",
        r"  \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l@{}l@{}*{7}{r@{}}r}",
        r"    \toprule",
        r"    \multirow{2}{*}{Drafter / target} & \multirow{2}{*}{Mask} & \multicolumn{8}{c}{Extension size $E$} \\",
        r"    \cmidrule(l){3-10}",
        r"    & & 0 & 1 & 2 & 3 & 4 & 5 & 6 & 7 \\",
    ]
    rows = list(mask_rows())
    for index, (name, label, values) in enumerate(rows):
        model = ""
        if index % 4 == 0:
            lines.append(r"    \midrule")
            maxima = [max(column) for column in zip(*(row[2] for row in rows[index:index + 4]))]
            drafter, size = name.split()
            model = rf"\multirow{{4}}{{*}}{{\shortstack[l]{{{drafter}\\Qwen3-{size}}}}}"
        cells = [best_cell(value, peak) for value, peak in zip(values, maxima)]
        lines.append("    " + " & ".join([model, label, *cells]) + r" \\")
    lines.extend([
        r"    \bottomrule",
        r"  \end{tabular*}",
        r"  \caption{Absolute acceptance length for all four drafter--target pairs, four masks and extension sizes $E=0,\ldots,7$ on the full 880-conversation split. At $E=0$, the Causal Block layout changes native attention, while the other three layouts coincide. Figure~\ref{fig:mask-widths} plots the same results. Shading marks each column maximum within a model pair, including ties.}",
        r"  \label{tab:mask-ablation}",
        r"\end{table*}",
    ])
    return lines


INITIALIZERS = {"init_mask": "Mask embedding", "init_copy6": "Copy slot 6", "e7_d2": "Copy slot 7"}


def delay_results():
    depths = {(row["model"], int(row["delay"])): row for row in load("delay") if row["extra"] == "7"}
    native = {row["model"]: float(row["native"]) for row in load("main-results")}
    lines = [
        r"\begin{table}[!htb]",
        r"  \centering",
        r"  \small",
        r"  \begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}c@{}c@{}c@{}c@{}c@{}c@{}}",
        r"    \toprule",
        r"    \multirow{2}{*}{Delay} & \multirow{2}{*}{Saved} & \multicolumn{2}{c@{}}{DSpark} & \multicolumn{2}{c@{}}{DFlash} \\",
        r"    \cmidrule(l){3-4}\cmidrule(l){5-6}",
        r"    & & 4B & 8B & 4B & 8B \\",
        r"    \midrule",
    ]
    for depth in range(5):
        cells = []
        for model in MODELS:
            row = depths[model, depth]
            assert int(row["total_rows"]) == 70 - 7 * depth
            assert abs(float(row["total_saved_pct"]) - 10 * depth) < 1e-9
            full_gain = float(depths[model, 0]["tau_round"]) - native[model]
            assert full_gain > 0
            retained = 100 * (float(row["tau_round"]) - native[model]) / full_gain
            assert abs(retained - float(row["retention_pct"])) < 1e-8
            if depth:
                assert float(row["tau_round"]) < float(depths[model, depth - 1]["tau_round"])
                cells.append(rf"{retained:.2f}\%")
            else:
                cells.append(r"\textbf{100\%}")
        lines.append(rf"    {depth} & {10 * depth}\% & " + " & ".join(cells) + r" \\")
    lines.extend([
        r"    \bottomrule",
        r"  \end{tabular*}",
        r"  \caption{Saved reports the percentage of backbone query rows skipped relative to Full Stretch ($d=0$). "
        r"Each model column reports the share of Full Stretch's gain in mean acceptance length over native drafting retained at delay $d$.}",
        r"  \label{tab:delay-ablation}",
        r"\end{table}",
    ])
    return lines


def cost_rows():
    rows = load("training-cost")
    final = {(row["family"], int(row["trained_width"])): row for row in load("training-curves")
             if row["physical_width"] == "7" and row["step"] == "26160"}
    assert len(rows) == len(final) == 6
    for family in ("DSpark", "DFlash"):
        settings = {int(row["width"]): row for row in rows if row["family"] == family.lower()}
        baseline = float(settings[7]["measured_step_seconds"])
        work = float(settings[7]["step_major_pf"])
        native = float(final[family.lower(), 7]["tau_round"])
        for width in (7, 5, 4):
            row = settings[width]
            assert (row["checkpoint_step"], row["global_batch_size"]) == ("3000", "512")
            seconds = (float(row["forward_seconds"]) + float(row["reverse_seconds"])) / 2
            saved = 100 * (1 - seconds / baseline)
            assert abs(seconds - float(row["measured_step_seconds"])) < 1e-8
            assert abs(saved - float(row["measured_step_seconds_reduction_pct"])) < 1e-8
            labels = int(row["valid_labels"])
            flops_saved = 100 * (1 - float(row["step_major_pf"]) / work)
            match = final[family.lower(), width]
            length = float(match["tau_round"])
            change = 100 * (length / native - 1)
            assert abs(change - float(match["gain_vs_b7_pct"])) < 1e-8
            yield family, width, labels, seconds, saved, flops_saved, length, change


def training_cost():
    lines = [
        r"\begin{table*}[!t]",
        r"  \centering",
        r"  \small",
        r"  \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrrr@{}}",
        r"    \toprule",
        r"    \multirow{2}{*}{Drafter} & \multirow{2}{*}{Width} & \multicolumn{4}{c}{Training update} & \multicolumn{2}{c@{}}{Seven proposals} \\",
        r"    \cmidrule(lr){3-6}\cmidrule(l){7-8}",
        r"    & & Labels & s/step & Time saved (\%) & FLOPs saved (\%) & $\tau$ & $\delta{\tau}$ (\%) \\",
    ]
    for family, width, labels, seconds, saved, flops_saved, length, change in cost_rows():
        if width == 7:
            lines.append(r"    \midrule")
        pair = rf"\multirow{{3}}{{*}}{{{family}}}" if width == 7 else ""
        cells = [f"{labels:,}", f"{seconds:.3f}", f"{saved:.2f}", f"{flops_saved:.2f}",
                 f"{length:.3f}", f"${change:.2f}$"]
        lines.append("    " + " & ".join([pair, f"b{width}", *cells]) + r" \\")
    lines.extend([
        r"    \bottomrule",
        r"  \end{tabular*}",
        r"  \caption{Training cost and seven-proposal acceptance length for Qwen3-4B. We time one fixed-batch update at step 3,000 and estimate major matrix work per update. Positive savings denote reductions relative to each drafter's b7. At step 26,160, $\delta{\tau}$ is the signed percentage change $100(\tau_{\mathrm{variant}}/\tau_{\mathrm{b7}}-1)$ on the full split.}",
        r"  \label{tab:training-cost}",
        r"\end{table*}",
    ])
    return lines


def domain_rows():
    rows = load("prefix-domains")
    groups = [{row["domain"]: row for row in rows if row["model"] == model}
              for model in ("spark-4b", "b7-4b")]
    assert len(groups[0]) == 11 and groups[0].keys() == groups[1].keys()
    labels = {"qa": "QA", "rag": "RAG", "stem": "STEM"}
    counts = ("eligible", "native_seven", "both_eight")
    order = sorted(groups[0], key=lambda name: int(groups[0][name]["native_seven"])
                   / int(groups[0][name]["eligible"]), reverse=True)
    for domain in [*order, "pooled"]:
        values = [labels.get(domain, domain.capitalize())]
        for group in groups:
            selected = group.values() if domain == "pooled" else [group[domain]]
            total, seven, both = (sum(int(row[key]) for row in selected) for key in counts)
            assert 0 <= both <= seven <= total and seven > 0
            values.extend(f"{100 * rate:.1f}" for rate in (seven / total, both / total, both / seven))
        yield values


def domain_results():
    lines = [
        r"\begin{table}[t]",
        r"  \centering",
        r"  \small",
        r"  \begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l@{}r@{}r@{}r@{}r@{}r@{}r@{}}",
        r"    \toprule",
        r"    \multirow{2}{*}{Domain} & \multicolumn{3}{c@{}}{DSpark} & \multicolumn{3}{c@{}}{DFlash} \\",
        r"    \cmidrule(l){2-4}\cmidrule(l){5-7}",
        r"    & Full & Joint & Cond. & Full & Joint & Cond. \\",
        r"    \midrule",
    ]
    for row in domain_rows():
        if row[0] == "Pooled":
            lines.append(r"    \midrule")
        lines.append("    " + " & ".join(row) + r" \\")
    lines.extend([
        r"    \bottomrule",
        r"  \end{tabular*}",
        r"  \caption{Full acceptance by domain with Qwen3-4B (\%). Full and Joint are the solid bars and hatched regions "
        r"in Figure~\ref{fig:native-acceptance}. Cond. divides Joint by Full before rounding. "
        r"The last row pools counts across domains.}",
        r"  \label{tab:domain-acceptance}",
        r"\end{table}",
    ])
    return lines


if __name__ == "__main__":
    for name, lines in (("main-results", main_results()), ("mask-ablation", mask_results()),
                        ("delay-ablation", delay_results()), ("protection-depth", depth_results()),
                        ("training-cost", training_cost()),
                        ("domain-acceptance", domain_results())):
        (TABLE / f"{name}.tex").write_text("\n".join(lines) + "\n")
