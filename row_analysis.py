"""Analyze every row of an uploaded CSV with the LLM (batch processing, not RAG).

RAG retrieves only the few rows most similar to a question, so it cannot answer questions that need every row
("which tracks fit a wedding?"). Here the model looks at all rows, a batch at a time, and labels each one.
"""
import json
import re
import time

import pandas as pd
import streamlit as st
from langchain_community.llms import Ollama

DEFAULT_INSTRUCTION = """You are a DJ assistant. Decide whether each track fits a WEDDING, a RAVE, BOTH, or NEITHER.

Wedding: broad appeal across ages, BPM roughly 90-130 (slow songs are welcome for the first dance), clean or no lyrics, familiar genres (pop, soul, funk, disco, rock, Latin), medium to high danceability.
Rave: BPM roughly 125-150 (or 160-180 for drum & bass), electronic genres (techno, house, trance, drum & bass, hardstyle), high danceability; instrumental tracks and long tracks are fine.
Both: upbeat crossover tracks, e.g. dance-pop, disco or house at about 118-128 BPM with high danceability and clean lyrics.

Base each decision on BPM, genre, style, danceability, lyric content and language, and mention the deciding values in the reason."""
DEFAULT_LABELS = "WEDDING, RAVE, BOTH, NEITHER"
BATCH_SIZE = 15        # rows per request; small enough for local models to answer every row reliably
CONTEXT_TOKENS = 8192  # Ollama's default context is small (2-4k) and silently cuts longer prompts
ROW_WARNING = 500
NO_ANSWER = "(no answer)"


def combine_tables(csv_tables):
    """One table with every row of every uploaded CSV, plus where each row came from."""
    frames = []
    for name, df in csv_tables:
        df = df.copy()
        df.insert(0, "Row", range(2, len(df) + 2))  # matches the spreadsheet line number (line 1 is the header)
        df.insert(0, "File", name)
        frames.append(df)
    table = pd.concat(frames, ignore_index=True).fillna("")
    table.insert(0, "ID", range(1, len(table) + 1))
    return table


def format_row(row, data_columns):
    values = [f"{col}: {row[col]}" for col in data_columns if str(row[col]).strip()]
    return f"Item {row['ID']}: " + " | ".join(values)


def build_batch_prompt(instruction, labels, rows_text):
    return (
        f"{instruction}\n\n"
        f"Allowed labels: {', '.join(labels)}.\n\n"
        "Here are the items to analyze, one per line:\n"
        f"{rows_text}\n\n"
        "Return JSON only, in exactly this format, with one entry for EVERY item above:\n"
        '{"results": [{"id": <item number>, "label": "<one of the allowed labels>", '
        '"reason": "<one short sentence>"}]}'
    )


UNQUOTED_LABEL = re.compile(r'("label"\s*:\s*)([A-Za-z][A-Za-z0-9 _&/-]*?)(\s*[,}])')


def repair_json(text):
    """Fix the most common mistake without JSON mode: a label written without quotes ("label": RAVE)."""
    return UNQUOTED_LABEL.sub(r'\1"\2"\3', text)


def extract_items(text):
    """Find the result objects in the model's reply.

    We don't use Ollama's JSON mode (it makes generation about 4x slower), so the reply may wrap the JSON in
    extra text or a ```json code block, or have a small mistake. Try the whole JSON first; if that fails,
    read each {...} object on its own so one broken entry doesn't lose the whole batch.
    """
    text = repair_json(text)
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            data = json.loads(text[start:end + 1])
            items = data.get("results", []) if isinstance(data, dict) else data
            if isinstance(items, list) and items:
                return items
        except json.JSONDecodeError:
            pass
    items = []
    for match in re.finditer(r"\{[^{}]*\}", text):
        try:
            items.append(json.loads(match.group(0)))
        except json.JSONDecodeError:
            continue
    return items


def parse_results(text):
    """Return {id: (label, reason)} from the model's reply, ignoring anything malformed."""
    parsed = {}
    for item in extract_items(text):
        if not isinstance(item, dict):
            continue
        try:
            item_id = int(item.get("id"))
        except (TypeError, ValueError):
            continue
        parsed[item_id] = (str(item.get("label", "")).strip().upper(), str(item.get("reason", "")).strip())
    return parsed


def analyze_batch(llm, instruction, labels, batch, data_columns):
    rows_text = "\n".join(format_row(row, data_columns) for _, row in batch.iterrows())
    try:
        response = llm.invoke(build_batch_prompt(instruction, labels, rows_text))
    except Exception as e:
        st.warning(f"The model returned an error for one batch: {e}")
        return {}
    wanted = set(batch["ID"])
    return {k: v for k, v in parse_results(response).items() if k in wanted}


def run_analysis(table, instruction, labels, model):
    # No format="json": Ollama's JSON mode checks every token and was ~4x slower with llama3 on a laptop.
    # The prompt still asks for JSON; parse_results() handles imperfect replies and missing rows are retried.
    llm = Ollama(model=model, temperature=0, num_ctx=CONTEXT_TOKENS)
    data_columns = [c for c in table.columns if c not in ("ID", "File", "Row")]
    batches = [table.iloc[i:i + BATCH_SIZE] for i in range(0, len(table), BATCH_SIZE)]
    answers = {}
    progress = st.progress(0.0, text=f"Analyzing {len(table)} rows with {model}...")
    start = time.time()
    for n, batch in enumerate(batches, 1):
        answers.update(analyze_batch(llm, instruction, labels, batch, data_columns))
        # Small models sometimes skip items in a long list: ask again for just the missing ones.
        missing = batch[~batch["ID"].isin(answers)]
        if len(missing):
            answers.update(analyze_batch(llm, instruction, labels, missing, data_columns))
        done = min(n * BATCH_SIZE, len(table))
        progress.progress(n / len(batches), text=f"Analyzed {done} of {len(table)} rows with {model}...")
    progress.empty()

    result = table.copy()
    result.insert(1, "Label", [answers.get(i, (NO_ANSWER, ""))[0] for i in result["ID"]])
    result.insert(2, "Reason", [answers.get(i, ("", ""))[1] for i in result["ID"]])
    return {
        "table": result.drop(columns=["ID"]),
        "model": model,
        "seconds": time.time() - start,
        "batches": len(batches),
        "instruction": instruction,
        "labels": labels,
    }


def short_name(model):
    return model.removesuffix(":latest")


def render_panel(models):
    """The 'Analyze all rows' panel. Shown only when the current data source is a CSV.

    models: one model, or several when the sidebar compares models (each analyzes every row, results side by side).
    """
    csv_tables = st.session_state.get("csv_tables")
    if not csv_tables:
        return
    table = combine_tables(csv_tables)
    files = ", ".join(name for name, _ in csv_tables)
    analysis = st.session_state.get("row_analysis")
    model_names = " and ".join(models) if len(models) <= 2 else ", ".join(models[:-1]) + f" and {models[-1]}"

    panel = st.container(key="row-analysis-panel")  # key gives a CSS class for styling in styles.css
    with panel.expander(f"Analyze all rows · {files} · {len(table):,} rows", expanded=analysis is not None):
        st.caption(
            "Chat and compare use RAG: they only see the few rows most similar to your question. "
            "This sends every row to the model, in batches, and labels each one."
        )
        instruction = st.text_area("Instruction for each row", value=DEFAULT_INSTRUCTION, height=220,
                                   key="row_analysis_instruction")
        labels_text = st.text_input("Allowed labels (comma-separated)", value=DEFAULT_LABELS,
                                    key="row_analysis_labels")
        labels = [l.strip().upper() for l in labels_text.split(",") if l.strip()]
        batches = -(-len(table) // BATCH_SIZE)
        if len(models) == 1:
            st.caption(f"{len(table):,} rows → {batches} request(s) of up to {BATCH_SIZE} rows to {models[0]}.")
        else:
            st.caption(f"{len(table):,} rows → {batches} request(s) of up to {BATCH_SIZE} rows to each of "
                       f"{len(models)} models (from Compare answers in the sidebar), one model after the other.")
        if len(table) * len(models) > ROW_WARNING:
            st.warning(f"{len(table):,} rows × {len(models)} model(s) can take a long time with local models. "
                       "Consider a smaller sample for a live demo.")

        if st.button(f"Analyze {len(table):,} rows with {model_names}", type="primary", disabled=not labels):
            runs = [run_analysis(table, instruction, labels, m) for m in models]
            st.session_state.row_analysis = {"runs": runs, "labels": labels, "id": str(time.time())}
            st.rerun()

        if analysis:
            if len(analysis["runs"]) == 1:
                render_results(analysis["runs"][0], analysis["id"])
            else:
                render_comparison(analysis)


def label_order(labels, counts_index):
    """Allowed labels first (in the user's order), then anything else the models came up with."""
    return [l for l in labels if l in counts_index] + [l for l in counts_index if l not in labels]


def report_odd_labels(counts, labels, who=""):
    unexpected = [l for l in counts.index if l not in labels and l != NO_ANSWER]
    if NO_ANSWER in counts:
        st.warning(f"{who}{int(counts[NO_ANSWER])} row(s) got no answer from the model, even after a retry.")
    if unexpected:
        st.info(f"{who}The model also used labels you didn't allow: {', '.join(unexpected)}.")


def render_results(analysis, analysis_id):
    result = analysis["table"]
    rows = len(result)
    st.markdown(f"**Results** · {analysis['model']} · {rows:,} rows in {analysis['seconds']:.0f} s "
                f"({analysis['batches']} requests)")

    counts = result["Label"].value_counts()
    shown_labels = label_order(analysis["labels"], counts.index)
    cols = st.columns(max(1, len(shown_labels)))
    for col, label in zip(cols, shown_labels):
        col.metric(label, int(counts[label]))
    report_odd_labels(counts, analysis["labels"])

    selected = st.multiselect("Show labels", options=shown_labels, default=shown_labels,
                              key=f"row_analysis_filter_{analysis_id}")
    st.dataframe(result[result["Label"].isin(selected)], hide_index=True, width="stretch")
    st.download_button("Download results as CSV", result.to_csv(index=False).encode("utf-8"),
                       file_name="row_analysis.csv", mime="text/csv")


def render_comparison(analysis):
    """Several models labelled the same rows: one table with their labels side by side."""
    runs, labels, analysis_id = analysis["runs"], analysis["labels"], analysis["id"]
    names = [short_name(r["model"]) for r in runs]
    data = runs[0]["table"].drop(columns=["Label", "Reason"])  # File, Row and the CSV columns (same for every run)
    model_labels = pd.DataFrame({n: r["table"]["Label"] for n, r in zip(names, runs)})
    agree = (model_labels.nunique(axis=1) == 1) & (model_labels.iloc[:, 0] != NO_ANSWER)

    timing = " · ".join(f"{n} {r['seconds']:.0f} s" for n, r in zip(names, runs))
    st.markdown(f"**Results** · {len(data):,} rows · {timing}")

    st.metric("Models agree", f"{int(agree.sum())} of {len(data)} rows",
              help="Rows where every model chose the same label.")
    all_counts = {n: r["table"]["Label"].value_counts() for n, r in zip(names, runs)}
    every_label = label_order(labels, pd.concat(all_counts.values()).index.unique())
    counts_table = pd.DataFrame({n: [int(c.get(l, 0)) for l in every_label] for n, c in all_counts.items()},
                                index=pd.Index(every_label, name="Label"))
    st.caption("Rows per label, by model")
    st.dataframe(counts_table, width="content")
    for n, c in all_counts.items():
        report_odd_labels(c, labels, who=f"{n}: ")

    result = pd.concat([model_labels.add_suffix(" label")], axis=1)
    result.insert(len(names), "Agree", agree.map({True: "yes", False: "no"}))
    for n, r in zip(names, runs):
        result[f"{n} reason"] = r["table"]["Reason"]
    result = pd.concat([result, data], axis=1)

    only_disagree = st.toggle("Show only rows where the models disagree", key=f"row_analysis_disagree_{analysis_id}")
    selected = st.multiselect("Show labels (a row is shown if any model chose one of them)",
                              options=every_label, default=every_label, key=f"row_analysis_filter_{analysis_id}")
    shown = model_labels.isin(selected).any(axis=1)
    if only_disagree:
        shown &= ~agree
    st.dataframe(result[shown], hide_index=True, width="stretch")
    st.download_button("Download results as CSV", result.to_csv(index=False).encode("utf-8"),
                       file_name="row_analysis_compare.csv", mime="text/csv")
