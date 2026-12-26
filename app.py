
import json
import os
import re
import uuid
from difflib import SequenceMatcher

import pandas as pd
import plotly.express as px
from flask import (
    Flask,
    Response,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.utils import secure_filename

from modules.data_upload import allowed_file, read_dataset

# ----------------------------------
# 1. Flask Application Configuration
# ----------------------------------

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "local-development-key")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


def dataset_page_data(df, filename):
    insights, analysis_charts, _ = build_dataset_analysis(df, filename)
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "filename": filename,
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_records": int(df.duplicated().sum()),
        "column_names": df.columns.tolist(),
        "column_types": [
            {"name": str(name), "type": str(dtype)}
            for name, dtype in df.dtypes.items()
        ],
        "preview": (
            df.head(5)
            .fillna("")
            .astype(str)
            .to_dict(orient="records")
        ),
        "insights": insights,
        "analysis_charts": analysis_charts,
        "report_summary": " ".join(insights[:3]),
    }


def build_dataset_analysis(df, filename):
    profile = column_profile(df)
    numeric_columns = [
        column for column in df.select_dtypes(include="number").columns
        if profile[column]["kind"] == "numeric"
    ]
    category_columns = [
        column for column in df.columns if profile[column]["kind"] == "categorical"
    ]
    missing_total = int(df.isna().sum().sum())
    duplicate_total = int(df.duplicated().sum())
    insights = [f"The dataset has {len(df):,} rows and {len(df.columns):,} columns."]
    kind_counts = pd.Series(
        [details["kind"] for details in profile.values()]
    ).value_counts()
    insights.append(
        "Detected column roles: "
        + ", ".join(f"{kind} {int(count)}" for kind, count in kind_counts.items())
        + "."
    )
    charts = []

    if missing_total:
        missing_by_column = df.isna().sum().sort_values(ascending=False)
        missing_column = missing_by_column.index[0]
        insights.append(
            f"{missing_total:,} values are missing; {missing_column} has the most "
            f"({int(missing_by_column.iloc[0]):,})."
        )
    else:
        insights.append("There are no missing values.")

    if duplicate_total:
        insights.append(f"There are {duplicate_total:,} duplicate rows.")
    else:
        insights.append("There are no duplicate rows.")

    usable_numeric = []
    for column in numeric_columns:
        values = df[column].dropna()
        if values.empty:
            continue
        usable_numeric.append(column)
        insights.append(
            f"{column}: average {values.mean():,.4g}, median {values.median():,.4g}, "
            f"range {values.min():,.4g} to {values.max():,.4g}."
        )
        if len(usable_numeric) == 1:
            figure = px.histogram(df, x=column, title=f"Distribution of {column}")
            figure.update_layout(height=320, margin={"l": 20, "r": 20, "t": 55, "b": 30})
            charts.append({"title": f"Distribution of {column}", "figure": json.loads(figure.to_json())})
        if len(usable_numeric) == 3:
            break

    if len(numeric_columns) >= 2:
        correlations = df[numeric_columns].corr(numeric_only=True).abs()
        pairs = [
            (correlations.iloc[i, j], correlations.index[i], correlations.columns[j])
            for i in range(len(correlations))
            for j in range(i + 1, len(correlations))
            if pd.notna(correlations.iloc[i, j])
        ]
        if pairs:
            strength, first, second = max(pairs, key=lambda pair: pair[0])
            insights.append(
                f"The strongest numeric relationship is between {first} and {second} "
                f"(absolute correlation {strength:.3f})."
            )

    for column in category_columns:
        values = df[column].dropna()
        if values.empty or values.nunique() < 2:
            continue
        counts = values.astype(str).value_counts().head(8).sort_values()
        insights.append(f"Most common {column}: {counts.index[-1]} ({int(counts.iloc[-1]):,} rows).")
        figure = px.bar(
            x=counts.values,
            y=counts.index,
            orientation="h",
            labels={"x": "Count", "y": str(column)},
            title=f"Most common values in {column}",
        )
        figure.update_layout(height=320, margin={"l": 20, "r": 20, "t": 55, "b": 30})
        charts.append({"title": f"Most common values in {column}", "figure": json.loads(figure.to_json())})
        break

    if not usable_numeric:
        insights.append("No numeric columns were available for statistical summaries.")

    report_lines = [
        "# Dataset Analysis Report",
        "",
        f"File: {filename}",
        f"Rows: {len(df):,}",
        f"Columns: {len(df.columns):,}",
        f"Missing values: {missing_total:,}",
        f"Duplicate rows: {duplicate_total:,}",
        "",
        "## Insights",
        *[f"- {insight}" for insight in insights],
        "",
        "## Columns",
        *[f"- {column}: {dtype}" for column, dtype in df.dtypes.items()],
    ]
    return insights, charts, "\n".join(report_lines)


def matching_column(df, question):
    matches = matching_columns(df, question)
    return matches[0] if matches else None


def column_tokens(value):
    value = re.sub(r"\([^)]*\)", " ", str(value))
    value = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(value))
    tokens = []
    for token in re.findall(r"[a-z]+", value.casefold()):
        if token.endswith("ies") and len(token) > 4:
            token = token[:-3] + "y"
        elif token.endswith("s") and not token.endswith(("ss", "us", "is")) and len(token) > 3:
            token = token[:-1]
        if len(token) > 1:
            tokens.append(token)
    return tokens


COLUMN_CONCEPTS = {
    "money": {"income", "salary", "earnings", "pay", "wage", "compensation", "revenue", "sales", "turnover", "proceeds", "amount"},
    "score": {"mark", "score", "grade", "rating", "performance"},
    "age": {"age", "aged", "oldest", "youngest"},
    "quantity": {"quantity", "qty", "units", "volume", "amount"},
    "time": {"date", "time", "timestamp", "period", "monthly", "yearly", "daily"},
    "location": {"city", "country", "region", "location", "address"},
}
NON_COLUMN_TERMS = {
    "a", "an", "the", "of", "for", "in", "on", "to", "with", "and", "or",
    "is", "are", "was", "were", "be", "me", "my", "this", "that", "it",
    "show", "find", "give", "tell", "calculate", "what", "which", "who",
    "how", "many", "much", "about", "please", "column", "field", "value",
    "values", "data", "dataset", "record", "records", "row", "rows",
    "average", "mean", "maximum", "minimum", "max", "min", "highest",
    "lowest", "top", "bottom", "first", "last", "chart", "plot", "graph",
    "distribution", "summary", "overview", "details", "detail",
}


def column_profile(df):
    profile = {}
    for column in df.columns:
        series = df[column]
        values = series.dropna()
        name_tokens = column_tokens(column)
        name = " ".join(name_tokens)
        unique_ratio = values.nunique(dropna=True) / max(len(values), 1)

        if pd.api.types.is_datetime64_any_dtype(series):
            kind = "datetime"
        elif pd.api.types.is_numeric_dtype(series):
            id_named = any(token in {"id", "code", "index", "key"} for token in name_tokens)
            kind = "identifier" if id_named else "numeric"
        else:
            parsed_dates = pd.Series(dtype="datetime64[ns]")
            if len(values):
                sample = values.astype(str).head(100)
                parsed_dates = pd.to_datetime(sample, errors="coerce", format="mixed")
            date_ratio = parsed_dates.notna().mean() if len(parsed_dates) else 0
            id_named = any(token in {"id", "code", "index", "key"} for token in name_tokens)
            if id_named:
                kind = "identifier"
            elif date_ratio >= 0.95 or (
                date_ratio >= 0.8
                and any(token in name_tokens for token in ("date", "time", "month", "year", "day", "period", "created", "updated", "birth"))
            ):
                kind = "datetime"
            elif values.empty:
                kind = "categorical"
            else:
                average_length = values.astype(str).str.len().mean()
                kind = "text" if unique_ratio >= 0.5 and average_length >= 30 else "categorical"

        profile[column] = {
            "type": str(series.dtype),
            "kind": kind,
            "unique_ratio": unique_ratio,
            "semantic_name": name,
        }
    return profile


def concept_terms(tokens):
    found = set(tokens)
    for concept, terms in COLUMN_CONCEPTS.items():
        canonical_terms = {
            token for term in terms for token in column_tokens(term)
        }
        if found.intersection(canonical_terms):
            found.add(concept)
    return found


def column_match_scores(df, question, profile=None):
    question_tokens = [
        token for token in column_tokens(question)
        if token not in NON_COLUMN_TERMS
    ]
    if not question_tokens:
        return []

    question_concepts = concept_terms(question_tokens)
    profile = profile or column_profile(df)
    scores = []
    for column in df.columns:
        tokens = [token for token in column_tokens(column) if token not in NON_COLUMN_TERMS]
        if not tokens:
            continue
        token_set = set(tokens)
        column_concepts = concept_terms(tokens)
        score = 0.0
        if all(token in question_tokens for token in tokens):
            score = 1.0
        elif token_set.intersection(question_concepts) or column_concepts.intersection(question_concepts):
            score = 0.82
        else:
            fuzzy_matches = [
                max((SequenceMatcher(None, token, query).ratio() for query in question_tokens), default=0)
                for token in tokens
            ]
            if fuzzy_matches and min(fuzzy_matches) >= 0.82:
                score = 0.68 * sum(fuzzy_matches) / len(fuzzy_matches)

        if score:
            scores.append((column, score))
    return sorted(scores, key=lambda match: (-match[1], str(match[0]).casefold()))


def matching_columns(df, question):
    return [match[0] for match in column_match_scores(df, question)]


def resolve_column_label(df, label):
    return next((column for column in df.columns if str(column) == str(label)), None)


def is_datetime_column(series, name=None):
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if name and any(token in column_tokens(name) for token in ("date", "time", "month", "year", "day", "period", "created", "updated", "birth")):
        values = series.dropna().astype(str).head(100)
        if values.empty:
            return False
        return pd.to_datetime(values, errors="coerce", format="mixed").notna().mean() >= 0.8
    return False


def has_phrase(question, *phrases):
    normalized = question.casefold()
    return any(
        re.search(
            r"(?<!\w)" + re.escape(phrase).replace(r"\ ", r"\s+") + r"(?!\w)",
            normalized,
        )
        for phrase in phrases
    )


def detect_intent(question, df, context=None):
    question_lower = question.casefold()
    context = context or {}
    profile = column_profile(df)
    ranked_matches = column_match_scores(df, question, profile)
    mentioned_columns = [
        column for column, score in ranked_matches
        if score >= 0.75 and score >= ranked_matches[0][1] - 0.15
    ] if ranked_matches else []
    context_columns = [
        resolve_column_label(df, item)
        for item in context.get("columns", [])
    ]
    context_columns = [item for item in context_columns if item is not None]
    prior_column = resolve_column_label(df, context.get("column"))
    if not context_columns and prior_column is not None:
        context_columns = [prior_column]
    followup = (
        not mentioned_columns
        and bool(context_columns)
        and has_phrase(
            question_lower, "what about", "and the", "what is the", "show it",
            "compare it", "make a chart", "explain this", "tell me more",
            "top", "bottom", "maximum", "minimum", "average", "median",
            "standard deviation", "chart", "graph", "plot", "distribution",
        )
    )
    if followup:
        mentioned_columns = context_columns[:]
    elif (
        mentioned_columns
        and context_columns
        and has_phrase(question_lower, "compare it", "with that", "against that")
        and context_columns[0] not in mentioned_columns
    ):
        mentioned_columns.append(context_columns[0])

    column = mentioned_columns[0] if mentioned_columns else None
    if has_phrase(question_lower, "data quality"):
        intent = "data_quality"
    elif has_phrase(question_lower, "missing", "null", "empty"):
        intent = "missing_values"
    elif has_phrase(question_lower, "duplicate", "repeated", "duplicates"):
        intent = "duplicate_check"
    elif has_phrase(question_lower, "highest count", "most common", "frequent category", "category with"):
        intent = "category_summary"
    elif has_phrase(question_lower, "correlation", "correlate", "correlated"):
        intent = "correlation"
    elif has_phrase(question_lower, "compare", "versus", "relationship", "against", "vs"):
        intent = "comparison"
    elif has_phrase(question_lower, "trend", "trends", "over time", "monthly", "yearly", "daily"):
        intent = "trend_analysis"
    elif has_phrase(question_lower, "outlier", "outliers", "unusual", "anomalous", "anomaly"):
        intent = "outlier_detection"
    elif has_phrase(question_lower, "first", "head"):
        intent = "record_retrieval"
    elif has_phrase(question_lower, "last", "tail"):
        intent = "record_retrieval"
    elif re.search(r"\b(top|bottom)\s+\d+\b", question_lower) or has_phrase(question_lower, "top", "bottom", "rank", "ranking"):
        intent = "ranking"
    elif has_phrase(question_lower, "chart", "plot", "graph", "histogram", "pie", "box plot", "visualize", "visualise"):
        intent = "chart_generation"
    elif has_phrase(question_lower, "distribution"):
        intent = "distribution"
    elif has_phrase(question_lower, "who scored", "who has", "who had", "who earned", "who received", "who got", "which record has", "which customer has") and has_phrase(question_lower, "highest", "maximum", "max", "largest"):
        intent = "ranking"
    elif has_phrase(question_lower, "youngest", "lowest", "minimum", "min", "smallest"):
        intent = "minimum"
    elif has_phrase(question_lower, "highest", "maximum", "max", "largest", "oldest"):
        intent = "maximum"
    elif has_phrase(question_lower, "average", "mean"):
        intent = "average"
    elif has_phrase(question_lower, "median"):
        intent = "median"
    elif has_phrase(question_lower, "standard deviation", "std", "spread"):
        intent = "standard_deviation"
    elif has_phrase(question_lower, "sum", "total"):
        intent = "sum"
    elif has_phrase(question_lower, "count", "how many", "number of", "quantity"):
        intent = "count"
    elif (
        has_phrase(question_lower, "filter", "where", "greater than", "less than", "equal to", "more than", "at least", "at most", "after", "before")
        or (column is not None and re.search(r"(?:>=|<=|==|!=|>|<)", question_lower))
    ):
        intent = "filtering"
    elif has_phrase(question_lower, "find", "look up", "search") and (
        column is not None
        or any(
            any(token in {"name", "student", "customer", "employee", "patient", "user", "member"}
                for token in column_tokens(item))
            for item in df.columns
        )
    ):
        intent = "record_retrieval"
    elif has_phrase(question_lower, "record", "records", "details", "detail", "first", "last", "head", "tail"):
        intent = "record_retrieval"
    elif (
        has_phrase(question_lower, "explain", "describe")
        and column is not None
        and not has_phrase(question_lower, "all columns", "every column")
    ):
        intent = "column_summary"
    elif has_phrase(question_lower, "detailed analysis", "analysis", "insight", "insights", "patterns", "all columns", "every column"):
        intent = "detailed_analysis"
    elif has_phrase(question_lower, "summary", "overview", "describe", "summarize", "summarise", "explain"):
        intent = "dataset_overview"
    elif (
        has_phrase(question_lower, "column", "columns", "field", "fields")
        and not (
            column is not None
            and has_phrase(question_lower, "show", "display", "list", "get")
        )
    ):
        intent = "column_summary"
    elif has_phrase(question_lower, "show", "display", "list", "get") and column is not None:
        intent = "table_generation"
    elif has_phrase(question_lower, "explain", "tell me more") and column is not None:
        intent = "column_summary"
    elif has_phrase(question_lower, "next", "what else"):
        intent = "general_question"
    elif column is not None:
        intent = "column_summary"
    else:
        intent = "general_question"

    return {
        "intent": intent,
        "column": column,
        "columns": mentioned_columns,
        "profile": profile,
    }


def analyze_question(df, question, context=None):
    context = context or {}
    detected = detect_intent(question, df, context)
    intent = detected["intent"]
    profile = detected["profile"]
    columns = detected["columns"]
    column = detected["column"]
    numeric = list(df.select_dtypes(include="number").columns)
    measure_columns = [item for item in numeric if profile[item]["kind"] == "numeric"]
    date_columns = [
        item for item in df.columns
        if profile[item]["kind"] == "datetime" or is_datetime_column(df[item], item)
    ]

    def respond(text, chart=None, table=None, focus=column):
        memory = dict(context)
        memory["last_intent"] = intent
        if focus is not None:
            memory["column"] = str(focus)
        if intent in {"comparison", "correlation"} and len(columns) > 1:
            memory["columns"] = [str(item) for item in columns[:2]]
        elif focus is not None:
            memory["columns"] = [str(focus)]
        return text, chart, table, memory

    def make_table(frame, title):
        frame = frame.fillna("")
        return {
            "title": title,
            "headers": [str(item) for item in frame.columns],
            "rows": [[str(value) for value in row] for row in frame.values.tolist()],
        }

    def ask_column(options=None):
        candidates = options or measure_columns or list(df.columns)
        if candidates:
            return "Which column did you mean? I can use: " + ", ".join(
                str(item) for item in candidates[:6]
            ) + "."
        return "Which column would you like me to analyze?"

    def metric_selection():
        candidates = [item for item in columns if item in numeric]
        if len(candidates) > 1:
            scores = column_match_scores(df, question, profile)
            candidate_scores = [score for item, score in scores if item in candidates]
            if candidate_scores and max(candidate_scores) - min(candidate_scores) < 0.03:
                return None, candidates
            candidates = candidates[:1]
        if candidates:
            return candidates[0], []
        prior = resolve_column_label(df, context.get("column"))
        if prior is not None and prior in numeric:
            return prior, []
        if len(measure_columns) == 1:
            return measure_columns[0], []
        return None, measure_columns

    if df.empty:
        return respond("The uploaded dataset has no rows to analyze.")

    if intent == "general_question":
        if has_phrase(question, "next", "what next", "what else"):
            available = measure_columns or list(df.columns)
            sample_columns = ", ".join(str(item) for item in available[:4])
            return respond(
                f"What would you like to explore next? I can summarize columns, check data "
                f"quality, compare fields, or create a chart from {sample_columns}."
            )
        return respond(
            "I couldn't identify that request. Available columns are "
            + ", ".join(str(item) for item in df.columns)
            + ". Ask for a statistic, records, a filter, a comparison, a trend, or a chart."
        )

    if intent in {"dataset_overview", "detailed_analysis"}:
        rows = [
            f"{item}: {profile[item]['kind']} ({profile[item]['type']})"
            for item in df.columns
        ]
        lines = [
            f"{'Detailed analysis' if intent == 'detailed_analysis' else 'Dataset summary'}: "
            f"{len(df):,} rows and {len(df.columns):,} columns.",
            "Column profiles: " + "; ".join(rows) + ".",
            f"Data quality: {int(df.isna().sum().sum()):,} missing values and "
            f"{int(df.duplicated().sum()):,} duplicate rows.",
        ]
        for item in measure_columns[:8]:
            values = df[item].dropna()
            if len(values):
                lines.append(
                    f"{item}: mean {values.mean():,.4g}, median {values.median():,.4g}, "
                    f"standard deviation {values.std():,.4g}, range "
                    f"{values.min():,.4g} to {values.max():,.4g}."
                )
        for item in df.columns:
            if profile[item]["kind"] != "categorical":
                continue
            counts = df[item].dropna().astype(str).value_counts()
            if len(counts):
                lines.append(f"{item}: most common value {counts.index[0]} ({counts.iloc[0]} records).")
            if len(lines) >= 15:
                break
        if date_columns:
            lines.append("Date/time columns: " + ", ".join(str(item) for item in date_columns) + ".")
        if intent == "detailed_analysis" and len(measure_columns) > 1:
            corr = df[measure_columns].corr(numeric_only=True).abs()
            pairs = [
                (corr.iloc[i, j], corr.index[i], corr.columns[j])
                for i in range(len(corr))
                for j in range(i + 1, len(corr))
                if pd.notna(corr.iloc[i, j])
            ]
            if pairs:
                strength, first, second = max(pairs, key=lambda pair: pair[0])
                lines.append(f"Strongest numeric relationship: {first} and {second} (|r|={strength:.3f}).")
        return respond(" ".join(lines))

    if intent in {"missing_values", "data_quality"}:
        missing = df.isna().sum().sort_values(ascending=False)
        if has_phrase(question, "highest", "most", "which column"):
            if missing.empty or int(missing.max()) == 0:
                return respond("There are no missing values in any column.")
            return respond(f"{missing.index[0]} has the most missing values: {int(missing.iloc[0]):,}.")
        if intent == "data_quality":
            counts = missing[missing > 0]
            by_column = ", ".join(f"{name}: {count}" for name, count in counts.items()) or "none"
            return respond(
                f"Data quality: {int(counts.sum()):,} missing cells ({by_column}), "
                f"{int(df.duplicated().sum()):,} duplicate rows."
            )
        if column is not None:
            return respond(f"{column} has {int(df[column].isna().sum()):,} missing values.")
        details = ", ".join(f"{name}: {count}" for name, count in missing.items() if count)
        return respond(
            f"There are {int(missing.sum()):,} missing values across the dataset."
            + (f" By column: {details}." if details else " No columns contain missing values.")
        )

    if intent == "duplicate_check":
        duplicates = df[df.duplicated(keep=False)]
        if has_phrase(question, "show", "display", "list") and not duplicates.empty:
            return respond(
                f"Found {int(df.duplicated().sum()):,} duplicate rows.",
                table=make_table(duplicates.head(10), "Duplicate records"),
            )
        return respond(f"The dataset contains {int(df.duplicated().sum()):,} duplicate rows.")

    if intent == "category_summary":
        categories = [item for item in columns if profile[item]["kind"] == "categorical"]
        if not categories:
            categories = [
                item for item in df.columns
                if profile[item]["kind"] == "categorical"
            ]
        if not categories:
            return respond("This dataset has no categorical columns to compare.")
        if len(categories) > 1 and not any(
            score >= 1.0
            for item, score in column_match_scores(df, question, profile)
            if item in categories
        ):
            return respond(ask_column(categories))
        category = categories[0]
        counts = df[category].fillna("(missing)").astype(str).value_counts().head(20)
        if counts.empty:
            return respond(f"{category} has no values to count.")
        figure = px.bar(
            x=counts.index,
            y=counts.values,
            labels={"x": str(category), "y": "Count"},
            title=f"Counts by {category}",
        )
        return respond(
            f"The most frequent {category} value is {counts.index[0]} "
            f"({counts.iloc[0]:,} records).",
            json.loads(figure.to_json()),
            table=make_table(
                counts.rename_axis(str(category)).reset_index(name="Count"),
                f"Counts by {category}",
            ),
            focus=category,
        )

    if intent == "outlier_detection":
        checked = [item for item in columns if item in numeric]
        if not checked:
            checked = measure_columns
        if not checked:
            return respond("Outlier detection requires at least one numeric column.")
        outlier_rows = []
        summaries = []
        for item in checked[:8]:
            values = df[item].dropna()
            if values.empty:
                continue
            low, high = values.quantile([0.25, 0.75])
            spread = high - low
            mask = (df[item] < low - 1.5 * spread) | (df[item] > high + 1.5 * spread)
            count = int(mask.sum())
            summaries.append(f"{item}: {count}")
            if count:
                outlier_rows.append(df.loc[mask])
        if not outlier_rows:
            return respond("No IQR-based outliers were found in the numeric columns checked.")
        candidates = pd.concat(outlier_rows).drop_duplicates().head(10)
        return respond(
            "Potential outliers using the 1.5×IQR rule: " + "; ".join(summaries) + ".",
            table=make_table(candidates, "Potential outlier records"),
        )

    if intent in {"average", "maximum", "minimum", "median", "sum", "standard_deviation"}:
        metric, ambiguous = metric_selection()
        if ambiguous:
            return respond(ask_column(ambiguous))
        if metric is None:
            return respond(ask_column())
        if not pd.api.types.is_numeric_dtype(df[metric]):
            return respond(f"{metric} is not numeric; I cannot calculate that statistic.")
        values = df[metric].dropna()
        if values.empty:
            return respond(f"{metric} contains no numeric values.")
        calculations = {
            "average": ("average", values.mean()),
            "maximum": ("maximum", values.max()),
            "minimum": ("minimum", values.min()),
            "median": ("median", values.median()),
            "sum": ("total", values.sum()),
            "standard_deviation": ("standard deviation", values.std()),
        }
        label, value = calculations[intent]
        return respond(f"The {label} of {metric} is {value:,.4g}.", focus=metric)

    if intent == "count":
        if column is None:
            return respond(f"There are {len(df):,} rows in the dataset.")
        return respond(f"There are {int(df[column].count()):,} non-missing values in {column}.")

    if intent in {"comparison", "correlation"}:
        selected_numeric = [item for item in columns if item in numeric]
        selected_category = [item for item in columns if profile[item]["kind"] == "categorical"]
        selected_dates = [item for item in columns if item in date_columns]
        if intent == "correlation" and len(selected_numeric) < 2:
            selected_numeric = measure_columns[:2]
        if len(selected_category) >= 2:
            first, second = selected_category[:2]
            counts = pd.crosstab(df[first].fillna("(missing)"), df[second].fillna("(missing)"))
            figure = px.imshow(
                counts,
                text_auto=True,
                title=f"{first} compared with {second}",
                aspect="auto",
            )
            return respond(
                f"Category counts for {first} compared with {second}.",
                json.loads(figure.to_json()),
                table=make_table(counts.reset_index(), f"{first} by {second}"),
                focus=first,
            )
        if len(selected_numeric) >= 2:
            first, second = selected_numeric[:2]
            valid = df[[first, second]].dropna()
            if len(valid) < 2:
                return respond(f"Not enough complete values to compare {first} and {second}.")
            corr = valid[first].corr(valid[second])
            figure = px.scatter(valid, x=first, y=second, title=f"{first} compared with {second}")
            figure.update_layout(height=320)
            explanation = (
                f"{first} and {second} have a correlation of {corr:.3f}."
                if pd.notna(corr) else f"Here is the comparison between {first} and {second}."
            )
            return respond(explanation, json.loads(figure.to_json()), focus=first)
        if len(selected_numeric) == 1 and selected_category:
            metric, category = selected_numeric[0], selected_category[0]
            grouped = df.groupby(category, dropna=False)[metric].mean().dropna().sort_values()
            if grouped.empty:
                return respond(f"No usable {metric} values are available by {category}.")
            figure = px.bar(
                x=grouped.index.astype(str), y=grouped.values,
                labels={"x": str(category), "y": f"Mean {metric}"},
                title=f"Mean {metric} by {category}",
            )
            return respond(
                f"The highest average {metric} is for {grouped.index[-1]} "
                f"({grouped.iloc[-1]:,.4g}).",
                json.loads(figure.to_json()),
                focus=metric,
            )
        if selected_category:
            category = selected_category[0]
            counts = df[category].fillna("(missing)").astype(str).value_counts().head(20)
            if len(counts):
                figure = px.bar(
                    x=counts.index,
                    y=counts.values,
                    labels={"x": str(category), "y": "Count"},
                    title=f"Counts by {category}",
                )
                return respond(
                    f"{category} has {counts.index[0]} as its most common value "
                    f"({counts.iloc[0]:,} records).",
                    json.loads(figure.to_json()),
                    focus=category,
                )
        if intent == "comparison" and has_phrase(question, "all", "every") and len(measure_columns) > 1:
            corr = df[measure_columns].corr(numeric_only=True)
            figure = px.imshow(corr, text_auto=".2f", title="Numeric column relationships", aspect="auto")
            return respond("Comparison heatmap for all numeric columns.", json.loads(figure.to_json()))
        if intent == "correlation" and len(measure_columns) >= 2:
            corr = df[measure_columns].corr(numeric_only=True)
            figure = px.imshow(corr, text_auto=".2f", title="Numeric correlations", aspect="auto")
            return respond("Correlation matrix for the numeric columns.", json.loads(figure.to_json()))
        if selected_numeric and selected_dates:
            return respond("Ask for a trend over time to compare a measure against a date field.")
        return respond(ask_column())

    if intent == "trend_analysis":
        date_column = next((item for item in columns if item in date_columns), None)
        if date_column is None and len(date_columns) == 1:
            date_column = date_columns[0]
        metric, ambiguous = metric_selection()
        if ambiguous:
            return respond(ask_column(ambiguous))
        if metric is None and len(measure_columns) == 1:
            metric = measure_columns[0]
        if date_column is None:
            return respond("I couldn't identify a date/time column in this dataset.")
        if metric is None:
            return respond("Which numeric measure should I chart over time?")
        dates = pd.to_datetime(df[date_column], errors="coerce", format="mixed")
        frequency = "Y" if has_phrase(question, "yearly", "annual", "by year") else "M"
        period = dates.dt.to_period(frequency).astype(str)
        grouped = df.assign(_period=period).groupby("_period")[metric].mean().dropna()
        if grouped.empty:
            return respond(f"No valid date/value pairs were found for {date_column} and {metric}.")
        figure = px.line(
            x=grouped.index, y=grouped.values, markers=True,
            labels={"x": str(date_column), "y": f"Mean {metric}"},
            title=f"{metric} over time",
        )
        change = "increased" if grouped.iloc[-1] > grouped.iloc[0] else "decreased" if grouped.iloc[-1] < grouped.iloc[0] else "was stable"
        return respond(
            f"Mean {metric} {change} from {grouped.iloc[0]:,.4g} to {grouped.iloc[-1]:,.4g}.",
            json.loads(figure.to_json()),
            focus=metric,
        )

    if intent in {"chart_generation", "distribution"}:
        numeric_candidates = [item for item in columns if item in numeric]
        if len(numeric_candidates) > 1:
            scores = column_match_scores(df, question, profile)
            selected_scores = [score for item, score in scores if item in numeric_candidates]
            if selected_scores and max(selected_scores) - min(selected_scores) < 0.03 and not has_phrase(question, "compare", "versus", "vs", "scatter"):
                return respond(ask_column(numeric_candidates))
        numeric_matches = [item for item in columns if item in numeric]
        if len(numeric_matches) >= 2:
            first, second = numeric_matches[:2]
            frame = df[[first, second]].dropna()
            figure = px.scatter(frame, x=first, y=second, title=f"{first} vs {second}")
            return respond(f"Scatter plot comparing {first} with {second}.", json.loads(figure.to_json()), focus=first)
        category_matches = [
            item for item in columns if profile[item]["kind"] == "categorical"
        ]
        if numeric_matches and category_matches:
            metric, category = numeric_matches[0], category_matches[0]
            grouped = df.groupby(category, dropna=False)[metric]
            grouped = grouped.sum(min_count=1) if has_phrase(question, "total", "sum", "sales", "revenue") else grouped.mean()
            grouped = grouped.dropna().sort_values()
            if not grouped.empty:
                figure = px.bar(
                    x=grouped.index.astype(str), y=grouped.values,
                    labels={"x": str(category), "y": str(metric)},
                    title=f"{metric} by {category}",
                )
                return respond(
                    f"Bar chart of {metric} by {category}; highest group is "
                    f"{grouped.index[-1]} ({grouped.iloc[-1]:,.4g}).",
                    json.loads(figure.to_json()),
                    focus=metric,
                )
        date_match = next((item for item in columns if item in date_columns), None)
        if date_match is None and has_phrase(question, "line") and len(date_columns) == 1:
            date_match = date_columns[0]
        if date_match and numeric_matches:
            metric = numeric_matches[0]
            dates = pd.to_datetime(df[date_match], errors="coerce", format="mixed")
            grouped = df.assign(_date=dates).groupby("_date")[metric].mean().dropna().sort_index()
            figure = px.line(
                x=grouped.index, y=grouped.values, markers=True,
                title=f"{metric} over {date_match}",
            )
            return respond(
                f"Line chart of {metric} over {date_match}.",
                json.loads(figure.to_json()),
                focus=metric,
            )
        if column is None and len(measure_columns) == 1:
            column = measure_columns[0]
        if column is None:
            return respond(ask_column())
        values = df[column].dropna()
        if values.empty:
            return respond(f"{column} has no values to chart.")
        if column in date_columns:
            metric, ambiguous = metric_selection()
            if ambiguous:
                return respond(ask_column(ambiguous))
            if metric is None:
                return respond("Which numeric measure should I plot over time?")
            dates = pd.to_datetime(df[column], errors="coerce", format="mixed")
            grouped = df.assign(_date=dates).groupby("_date")[metric].mean().dropna().sort_index()
            figure = px.line(x=grouped.index, y=grouped.values, title=f"{metric} over {column}", markers=True)
            return respond(f"Line chart of {metric} over time.", json.loads(figure.to_json()), focus=metric)
        if profile[column]["kind"] == "numeric":
            if has_phrase(question, "box", "box plot"):
                figure = px.box(df, y=column, title=f"{column} distribution and outliers")
            elif has_phrase(question, "bar"):
                category = next(
                    (item for item in df.columns if profile[item]["kind"] == "categorical"),
                    None,
                )
                if category is not None:
                    grouped = df.groupby(category)[column].mean().dropna().sort_values()
                    figure = px.bar(x=grouped.index.astype(str), y=grouped.values, title=f"Mean {column} by {category}")
                else:
                    figure = px.bar(df, y=column, title=f"{column} by record")
            elif has_phrase(question, "line"):
                figure = px.line(df, y=column, title=f"{column} by row order")
            else:
                figure = px.histogram(df, x=column, title=f"Distribution of {column}")
            reply = f"{column} ranges from {values.min():,.4g} to {values.max():,.4g}; mean {values.mean():,.4g}."
        else:
            counts = values.astype(str).value_counts().head(20)
            if has_phrase(question, "pie"):
                figure = px.pie(values=counts.values, names=counts.index, title=f"Distribution of {column}")
            else:
                figure = px.bar(x=counts.index, y=counts.values, title=f"Counts by {column}")
            reply = f"The most common {column} value is {counts.index[0]} ({counts.iloc[0]:,} records)."
        figure.update_layout(height=320, margin={"l": 20, "r": 20, "t": 55, "b": 30})
        return respond(reply, json.loads(figure.to_json()))

    if intent == "ranking":
        metric, ambiguous = metric_selection()
        if ambiguous:
            return respond(ask_column(ambiguous))
        if metric is None:
            return respond(ask_column())
        amount = re.search(r"\b(?:top|bottom)\s+(\d+)\b", question.casefold())
        who_question = has_phrase(question, "who", "which person", "which customer", "which employee", "which student")
        if who_question and amount is None and not has_phrase(question, "bottom", "lowest", "least"):
            maximum = df[metric].max()
            best_rows = df.loc[df[metric] == maximum]
            identity_columns = [
                item for item in df.columns
                if item != metric and any(
                    token in {"name", "student", "customer", "person", "employee", "patient", "user", "member"}
                    for token in column_tokens(item)
                )
            ]
            if identity_columns:
                identity = identity_columns[0]
                names = best_rows[identity].dropna().astype(str).head(5).tolist()
                subject = ", ".join(names) if names else "The matching record"
                return respond(
                    f"{subject} has the highest {metric} at {maximum:,.4g}.",
                    focus=metric,
                )
            return respond(
                f"The highest {metric} is {maximum:,.4g}; the matching record is shown below.",
                table=make_table(best_rows.head(5), f"Record(s) with highest {metric}"),
                focus=metric,
            )
        limit = min(int(amount.group(1)), 100) if amount else 5
        bottom = has_phrase(question, "bottom", "lowest", "least")
        rows = df.nsmallest(limit, metric) if bottom else df.nlargest(limit, metric)
        return respond(
            f"Here are the {len(rows):,} {'lowest' if bottom else 'highest'} {metric} records.",
            table=make_table(rows, f"{'Bottom' if bottom else 'Top'} records by {metric}"),
            focus=metric,
        )

    if intent == "filtering":
        condition = re.search(
            r"(?:where\s+)?(.+?)\s*(is\s+greater than|is\s+less than|is\s+after|is\s+before|is\s+at least|is\s+at most|is\s+equal to|at or after|at or before|not equal to|!=|>=|<=|==|=|>|<|contains|greater than|less than|after|before|at least|at most|equals|is)\s*(.+?)\s*$",
            question,
            re.IGNORECASE,
        )
        if condition is None:
            return respond("Specify a filter, for example: show rows where age is greater than 30.")
        column_text, operator, raw_value = condition.groups()
        choices = column_match_scores(df, column_text, profile)
        if not choices or choices[0][1] < 0.75:
            return respond(ask_column())
        filter_column = choices[0][0]
        operator = operator.casefold()
        raw_value = raw_value.strip().strip("\"'")
        series = df[filter_column]
        if filter_column in date_columns:
            try:
                value = pd.to_datetime(raw_value, errors="raise", format="mixed")
            except (TypeError, ValueError):
                return respond(f"{raw_value} is not a valid date for {filter_column}.")
            comparable = pd.to_datetime(series, errors="coerce", format="mixed")
            masks = {
                ">": comparable > value, "greater than": comparable > value,
                "is greater than": comparable > value,
                "is after": comparable > value,
                "after": comparable > value,
                ">=": comparable >= value, "at least": comparable >= value,
                "is at least": comparable >= value,
                "at or after": comparable >= value,
                "<": comparable < value, "less than": comparable < value,
                "is less than": comparable < value,
                "is before": comparable < value,
                "before": comparable < value,
                "<=": comparable <= value, "at most": comparable <= value,
                "is at most": comparable <= value,
                "at or before": comparable <= value,
                "=": comparable == value, "==": comparable == value,
                "is": comparable == value, "equals": comparable == value,
                "is equal to": comparable == value, "!=": comparable != value,
                "not equal to": comparable != value,
            }
            mask = masks.get(operator)
        elif pd.api.types.is_numeric_dtype(series):
            try:
                value = float(raw_value.replace(",", ""))
            except ValueError:
                return respond(f"{raw_value} is not a valid number for {filter_column}.")
            masks = {
                ">": series > value, "greater than": series > value,
                "is greater than": series > value,
                "after": series > value,
                ">=": series >= value, "at least": series >= value,
                "is at least": series >= value,
                "at or after": series >= value,
                "<": series < value, "less than": series < value,
                "is less than": series < value,
                "before": series < value,
                "<=": series <= value, "at most": series <= value,
                "is at most": series <= value,
                "at or before": series <= value,
                "=": series == value, "==": series == value,
                "is": series == value, "equals": series == value,
                "is equal to": series == value, "!=": series != value,
                "not equal to": series != value,
            }
            mask = masks.get(operator)
        elif operator == "contains":
            mask = series.astype(str).str.contains(raw_value, case=False, na=False, regex=False)
        elif operator in {"!=", "not equal to"}:
            mask = series.astype(str).str.casefold() != raw_value.casefold()
        else:
            mask = series.astype(str).str.casefold() == raw_value.casefold()
        if mask is None:
            return respond("That filter operation is not supported.")
        matches = df.loc[mask].head(10)
        return respond(
            f"The filter matched {int(mask.sum()):,} records. Showing up to 10.",
            table=make_table(matches, f"Filtered by {filter_column}"),
            focus=filter_column,
        )

    if intent == "record_retrieval":
        if has_phrase(question, "find", "look up", "search") and not has_phrase(question, "first", "last", "head", "tail"):
            query_lower = question.casefold()
            value_matches = []
            searchable = [
                item for item in df.columns
                if profile[item]["kind"] in {"categorical", "identifier"}
            ]
            for item in searchable:
                for value in df[item].dropna().astype(str).drop_duplicates().head(5000):
                    if len(value) >= 2 and re.search(
                        r"(?<!\w)" + re.escape(value.casefold()) + r"(?!\w)",
                        query_lower,
                    ):
                        value_matches.append((item, value))
            if value_matches:
                item, value = max(value_matches, key=lambda match: len(match[1]))
                matched = df.loc[df[item].astype(str).str.casefold() == value.casefold()]
                return respond(
                    f"Found {len(matched):,} records where {item} is {value}.",
                    table=make_table(matched.head(10), f"Records matching {value}"),
                    focus=item,
                )
            if has_phrase(question, "find", "look up", "search"):
                return respond("What name, identifier, or value should I search for?")
        amount = re.search(r"\b(?:first|last|head|tail)\s+(\d+)\b", question.casefold())
        limit = min(int(amount.group(1)), 100) if amount else 10
        last = has_phrase(question, "last", "tail")
        is_column_request = has_phrase(question, "column", "field", "values")
        frame = df[[column]] if column is not None and is_column_request else df
        records = frame.tail(limit) if last else frame.head(limit)
        return respond(
            f"Here are the {len(records):,} {'last' if last else 'first'} records.",
            table=make_table(records, f"{'Last' if last else 'First'} {len(records)} records"),
        )

    if intent == "column_summary":
        if column is None:
            return respond(ask_column())
        series = df[column]
        if column in date_columns:
            dates = pd.to_datetime(series, errors="coerce", format="mixed").dropna()
            if dates.empty:
                return respond(f"{column} contains no valid dates.")
            return respond(f"{column} spans {dates.min().date()} through {dates.max().date()}.")
        if pd.api.types.is_numeric_dtype(series):
            values = series.dropna()
            if values.empty:
                return respond(f"{column} contains no numeric values.")
            return respond(
                f"{column}: {values.count():,} values; mean {values.mean():,.4g}, "
                f"median {values.median():,.4g}, standard deviation {values.std():,.4g}, "
                f"range {values.min():,.4g} to {values.max():,.4g}."
            )
        counts = series.dropna().astype(str).value_counts().head(5)
        summary = ", ".join(f"{value} ({count})" for value, count in counts.items()) or "none"
        return respond(
            f"{column} is {profile[column]['kind']} with {series.nunique(dropna=True):,} "
            f"distinct values and {series.isna().sum():,} missing. Common values: {summary}."
        )

    if intent == "table_generation":
        frame = df[[column]] if column is not None else df
        records = frame.head(10)
        return respond(
            f"Here are the first {len(records):,} records.",
            table=make_table(records, f"First {len(records)} records"),
        )

    return respond(
        "I couldn't identify that analysis. Available columns: "
        + ", ".join(str(item) for item in df.columns)
        + ". Try a summary, statistic, filter, record lookup, comparison, trend, or chart."
    )


# ----------------------------------
# 4. Home Page and File Upload
# ----------------------------------

@app.route("/", methods=["GET", "POST"])
def home():
    page_data = {
        "rows": 0,
        "columns": 0,
        "filename": None,
        "missing_values": 0,
        "duplicate_records": 0,
        "column_names": [],
        "column_types": [],
        "preview": [],
        "insights": [],
        "analysis_charts": [],
        "report_summary": None,
        "chat_history": [],
    }
    message = None
    error = None

    if request.method == "POST":
        if "dataset" not in request.files:
            error = "No file selected."
        else:
            file = request.files["dataset"]
            if file.filename == "":
                error = "Please select a file."
            elif not allowed_file(file.filename):
                error = "Only CSV and XLSX files are allowed."
            else:
                try:
                    original_filename = secure_filename(file.filename)
                    extension = original_filename.rsplit(".", 1)[1].lower()
                    saved_filename = f"{uuid.uuid4().hex}.{extension}"
                    filepath = os.path.join(
                        app.config["UPLOAD_FOLDER"],
                        saved_filename
                    )
                    file.save(filepath)
                    df = read_dataset(filepath)
                    if len(df.columns) == 0:
                        raise ValueError("Dataset has no columns.")
                    session["dataset_file"] = saved_filename
                    session["dataset_name"] = original_filename
                    session.pop("chat_context", None)
                    page_data = dataset_page_data(df, original_filename)
                    initial_reply = (
                        f"I've successfully analysed {original_filename}. "
                        f"It contains {len(df):,} rows and {len(df.columns):,} columns. "
                        f"I found {int(df.isna().sum().sum()):,} missing values and "
                        f"{int(df.duplicated().sum()):,} duplicate rows. "
                        + " ".join(page_data["insights"][:3])
                    )
                    session["chat_history"] = [{"role": "assistant", "content": initial_reply}]
                    page_data["chat_history"] = session["chat_history"]
                    message = "Dataset uploaded successfully!"
                except Exception:
                    error = (
                        "Unable to read the dataset. "
                        "Please check your CSV or Excel file."
                    )
    else:
        saved_filename = session.get("dataset_file")
        if saved_filename:
            filepath = os.path.join(
                app.config["UPLOAD_FOLDER"],
                os.path.basename(saved_filename),
            )
            if os.path.isfile(filepath):
                try:
                    df = read_dataset(filepath)
                    page_data = dataset_page_data(
                        df,
                        session.get("dataset_name", saved_filename),
                    )
                    page_data["chat_history"] = session.get("chat_history", [])
                except Exception:
                    session.pop("dataset_file", None)
                    session.pop("dataset_name", None)
                    error = "The uploaded dataset could not be reopened. Please upload it again."
            else:
                session.pop("dataset_file", None)
                session.pop("dataset_name", None)

    return render_template(
        "index.html",
        **page_data,
        message=message,
        error=error,
        chat_error=session.pop("chat_error", None),
    )


@app.route("/chat", methods=["POST"])
def chat():
    question = request.form.get("user_message", "").strip()
    saved_filename = session.get("dataset_file")
    wants_json = request.accept_mimetypes.best == "application/json"

    def respond(reply, chart=None, table=None, status=200):
        if status == 200:
            history = session.get("chat_history", [])
            history.extend([
                {"role": "user", "content": question},
                {"role": "assistant", "content": reply},
            ])
            session["chat_history"] = history[-20:]
        if wants_json:
            return jsonify(reply=reply, chart=chart, table=table), status
        session["chat_error"] = reply if status != 200 else None
        return redirect(url_for("home") + "#chat-agent")

    if not question:
        return respond("Type a question first.", status=400)
    if not saved_filename:
        return respond("Upload a dataset before starting a chat.", status=400)

    filepath = os.path.join(
        app.config["UPLOAD_FOLDER"],
        os.path.basename(saved_filename),
    )
    if not os.path.isfile(filepath):
        session.pop("dataset_file", None)
        session.pop("dataset_name", None)
        return respond("That dataset is no longer available. Please upload it again.", status=400)

    try:
        df = read_dataset(filepath)
        reply, chart, table, chat_context = analyze_question(
            df,
            question,
            session.get("chat_context"),
        )
        session["chat_context"] = chat_context
    except Exception:
        return respond("I couldn't analyze that dataset. Please check the uploaded file.", status=400)

    return respond(reply, chart, table)


@app.route("/chat/clear", methods=["POST"])
def clear_chat():
    session["chat_history"] = []
    session.pop("chat_context", None)
    if request.accept_mimetypes.best == "application/json":
        return jsonify(reply="Chat cleared.", history=[])
    return redirect(url_for("home") + "#chat-agent")


@app.route("/reports/download")
def download_report():
    saved_filename = session.get("dataset_file")
    if not saved_filename:
        return redirect(url_for("home"))

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], os.path.basename(saved_filename))
    if not os.path.isfile(filepath):
        return redirect(url_for("home"))

    df = read_dataset(filepath)
    filename = session.get("dataset_name", saved_filename)
    _, _, report_text = build_dataset_analysis(df, filename)
    report_name = os.path.splitext(secure_filename(filename))[0] + "_analysis.md"
    return Response(
        report_text,
        mimetype="text/markdown",
        headers={"Content-Disposition": f'attachment; filename="{report_name}"'},
    )


# ----------------------------------
# 5. Handle File Size Errors
# ----------------------------------

@app.errorhandler(413)
def file_too_large(error):

    return render_template(
        "index.html",
        rows=0,
        columns=0,
        filename=None,
        missing_values=0,
        duplicate_records=0,
        column_names=[],
        column_types=[],
        preview=[],
        message=None,
        error="File is too large. Maximum allowed size is 16 MB."
    ), 413


# ----------------------------------
# 6. Run Flask Application
# ----------------------------------

if __name__ == "__main__":

    app.run(debug=True)
