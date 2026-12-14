from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILES = {
    "raw": Path("dataset") / "0_dataset_keluhan_raw.csv",
    "cleaned": Path("dataset") / "1_dataset_keluhan_cleaned.csv",
    "labeled": Path("dataset") / "2_dataset_labeled.csv",
    "clustering": Path("dataset") / "clustering",
    "metrics": Path("visualization") / "clustering_evaluation_metrics.csv",
}
CLUSTERING_OPTIONS = {
    "3AA — K-Means + TF-IDF": ("3AA.csv", "K-Means", "TF-IDF"),
    "3AB — DBSCAN + TF-IDF": ("3AB.csv", "DBSCAN", "TF-IDF"),
    "3BA — K-Means + Sentence Embedding": (
        "3BA.csv",
        "K-Means",
        "Sentence embedding",
    ),
    "3BB — DBSCAN + Sentence Embedding": (
        "3BB.csv",
        "DBSCAN",
        "Sentence embedding",
    ),
}

st.set_page_config(
    page_title="Analisis Keluhan Pengguna",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root,
    .stApp,
    [data-testid="stAppViewContainer"] {
        color-scheme: light;
        --text-color: #1f2937;
        --background-color: #f5f7f8;
        --secondary-background-color: #ffffff;
        --primary-color: #18776b;
        color: #1f2937;
        background:
            radial-gradient(ellipse at 12% 0%, rgba(32, 113, 108, .10), transparent 34%),
            #f5f7f8;
    }
    [data-testid="stAppViewContainer"] h1,
    [data-testid="stAppViewContainer"] h2,
    [data-testid="stAppViewContainer"] h3,
    [data-testid="stAppViewContainer"] p,
    [data-testid="stAppViewContainer"] label,
    [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] {
        color: #1f2937;
    }
    [data-testid="stSidebar"] {
        background: #102b2b !important;
    }
    [data-testid="stSidebar"] * {
        color: #eef7f4 !important;
    }
    header[data-testid="stHeader"] {
        background: #f5f7f8 !important;
    }
    .hero {
        padding: 1.7rem 2rem;
        margin: .25rem 0 1.4rem;
        border-radius: 18px;
        color: #f5fbf8;
        background: linear-gradient(115deg, #123f3c, #18776b);
        box-shadow: 0 14px 35px rgba(19, 63, 60, .15);
    }
    .hero h1 {
        margin: 0 0 .45rem;
        font-size: 2rem;
        letter-spacing: -.03em;
        color: #f5fbf8;
    }
    .hero p {
        margin: 0;
        color: #d7efea;
        font-size: 1rem;
    }
    .section-note {
        color: #53636b;
        font-size: .92rem;
        margin-top: -.5rem;
    }
    div[data-testid="stMetric"] {
        color: #1f2937 !important;
        background: #ffffff !important;
        border: 1px solid #dce5e3;
        padding: 1rem 1.1rem;
        border-radius: 13px;
        box-shadow: 0 5px 16px rgba(20, 50, 50, .04);
    }
    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] [data-testid="stMetricLabel"],
    div[data-testid="stMetric"] [data-testid="stMetricValue"],
    div[data-testid="stMetric"] [data-testid="stMetricDelta"] {
        color: #1f2937 !important;
    }
    [data-testid="stAppViewContainer"] input,
    [data-testid="stAppViewContainer"] textarea {
        color: #1f2937 !important;
        background-color: #ffffff !important;
    }
    [data-testid="stDataFrame"] {
        color-scheme: light;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def read_csv(path: str, modified_time: int) -> pd.DataFrame:
    del modified_time
    return pd.read_csv(path, encoding="utf-8-sig")


def load_table(relative_path: Path, required_columns: set[str]) -> pd.DataFrame:
    path = PROJECT_ROOT / relative_path
    if not path.is_file():
        raise FileNotFoundError(f"File tidak ditemukan: {path}")

    frame = read_csv(str(path), path.stat().st_mtime_ns)
    missing_columns = required_columns.difference(frame.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Kolom wajib ({missing}) tidak ditemukan pada {path}")
    if frame.empty:
        raise ValueError(f"File tidak berisi data: {path}")
    return frame


def show_data_error(error: Exception) -> None:
    st.error(f"Data proyek tidak dapat dimuat: {error}")
    st.caption("Pastikan aplikasi dijalankan dari folder proyek dan file data tersedia.")
    st.stop()


def hero(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner="Menyiapkan kamus preprocessing...")
def load_text_resources(
    dictionary_directory: str,
    stopword_path: str,
    files_signature: tuple[tuple[str, int], ...],
    stopword_modified: int,
) -> tuple[re.Pattern[str], set[str], dict[str, str]]:
    del files_signature, stopword_modified
    dictionary_dir = Path(dictionary_directory)
    dictionary_files = sorted(
        dictionary_dir.glob("*.json"),
        key=lambda path: (
            0 if path.stem.split("-")[0].isdigit() else 1,
            int(path.stem.split("-")[0])
            if path.stem.split("-")[0].isdigit()
            else path.name,
        ),
    )
    if not dictionary_files:
        raise FileNotFoundError(f"Kamus normalisasi tidak ditemukan: {dictionary_dir}")

    normalization: dict[str, str] = {}
    for dictionary_file in dictionary_files:
        with dictionary_file.open(encoding="utf-8") as file:
            entries = json.load(file)
        if not isinstance(entries, dict):
            raise ValueError(f"Format kamus harus berupa object JSON: {dictionary_file}")
        for word, replacement in entries.items():
            if not isinstance(word, str) or not isinstance(replacement, str):
                raise ValueError(f"Isi kamus harus berupa pasangan teks: {dictionary_file}")
            normalization.setdefault(word.casefold(), replacement.casefold())

    if not normalization:
        raise ValueError("Kamus normalisasi tidak memiliki entri.")
    terms = sorted(normalization, key=lambda term: (-len(term), term))
    normalization_pattern = re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(term) for term in terms) + r")(?!\w)"
    )

    with Path(stopword_path).open(encoding="utf-8") as file:
        stopword_data = json.load(file)
    if not isinstance(stopword_data, dict) or not isinstance(
        stopword_data.get("stopwords_id"), list
    ):
        raise ValueError("Stopword harus memiliki daftar 'stopwords_id'.")
    stopwords = stopword_data["stopwords_id"]
    if not all(isinstance(word, str) for word in stopwords):
        raise ValueError("Semua stopword harus berupa teks.")
    return (
        normalization_pattern,
        {word.casefold() for word in stopwords},
        normalization,
    )


def normalize_user_text(
    text: str,
    normalization_pattern: re.Pattern[str],
    stopwords: set[str],
    normalization: dict[str, str],
) -> str:
    prepared = text.casefold()
    prepared = re.sub(r"(?:https?://|www\.)\S+", " ", prepared)
    prepared = re.sub(r"[\d\W_]+", " ", prepared)
    prepared = re.sub(r"\s+", " ", prepared).strip()
    prepared = normalization_pattern.sub(
        lambda match: normalization[match.group(0)], prepared
    )
    prepared = re.sub(r"\s+", " ", prepared).strip()
    return " ".join(word for word in prepared.split() if word not in stopwords)


@st.cache_resource(show_spinner="Melatih model Logistic Regression dari data berlabel...")
def train_classifier(dataset_path: str, modified_time: int) -> Pipeline:
    data = read_csv(dataset_path, modified_time)
    if not {"content", "label"}.issubset(data.columns):
        raise ValueError("Dataset berlabel harus memiliki kolom 'content' dan 'label'.")
    data = data.dropna(subset=["content", "label"])
    if data["label"].nunique() < 2:
        raise ValueError("Model memerlukan sedikitnya dua kategori label.")

    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=50000,
                    max_df=0.98,
                    lowercase=False,
                    ngram_range=(1, 1),
                    min_df=1,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    C=10,
                    class_weight="balanced",
                    max_iter=3000,
                    solver="lbfgs",
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(data["content"].astype(str), data["label"].astype(str))
    return model


def overview_page() -> None:
    hero(
        "Analisis Keluhan Pengguna",
        "Eksplorasi topik dan klasifikasi keluhan aplikasi menggunakan machine learning.",
    )
    try:
        metrics = load_table(
            DATA_FILES["metrics"],
            {
                "file",
                "model",
                "algorithm",
                "representation",
                "clusters_scored",
                "noise_percent",
                "silhouette",
                "calinski_harabasz",
                "davies_bouldin",
            },
        )
        labeled = load_table(DATA_FILES["labeled"], {"id", "content", "label"})
    except (OSError, ValueError, UnicodeDecodeError, pd.errors.ParserError) as error:
        show_data_error(error)

    best_result = metrics.loc[metrics["silhouette"].idxmax()]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Jumlah keluhan", f"{len(labeled):,}")
    col2.metric("Kategori label", f"{labeled['label'].nunique()}")
    col3.metric("Eksperimen clustering", f"{len(metrics)}")
    col4.metric("Silhouette tertinggi", f"{best_result['silhouette']:.4f}")

    st.subheader("Fokus proyek")
    st.markdown(
        """
        Proyek ini membandingkan representasi **TF-IDF** dan **Sentence Embedding**
        dengan algoritma clustering **K-Means** dan **DBSCAN**. Hasil cluster
        kemudian diberi kategori keluhan dan digunakan untuk eksperimen klasifikasi.
        """
    )
    left, right = st.columns([1.2, 1])
    with left:
        st.markdown("#### Ringkasan eksperimen clustering")
        display_metrics = metrics[
            [
                "model",
                "clusters_scored",
                "noise_percent",
                "silhouette",
                "calinski_harabasz",
                "davies_bouldin",
            ]
        ].copy()
        display_metrics["noise_percent"] = display_metrics["noise_percent"].map(
            lambda value: f"{value:.2f}%"
        )
        display_metrics["silhouette"] = display_metrics["silhouette"].map(
            lambda value: f"{value:.4f}"
        )
        display_metrics["calinski_harabasz"] = display_metrics[
            "calinski_harabasz"
        ].map(lambda value: f"{value:.2f}")
        display_metrics["davies_bouldin"] = display_metrics["davies_bouldin"].map(
            lambda value: f"{value:.4f}"
        )
        st.dataframe(display_metrics, hide_index=True, width="stretch")
    with right:
        st.markdown("#### Hasil klasifikasi pada notebook")
        st.metric("Logistic Regression — accuracy", "64.37%")
        st.metric("Logistic Regression — macro F1", "64.10%")
        st.caption(
            "Metrik berasal dari evaluasi holdout 1.145 data yang tersimpan di notebook. "
            "Prediksi interaktif melatih ulang model pada seluruh data berlabel."
        )

    st.info(
        f"Silhouette tertinggi pada artefak saat ini adalah {best_result['model']} "
        f"({best_result['silhouette']:.4f}). Nilai ini tetap rendah, sehingga hasil "
        "clustering sebaiknya ditafsirkan bersama metrik lain dan pemeriksaan contoh teks."
    )


def clustering_page() -> None:
    hero(
        "Evaluasi Clustering",
        "Bandingkan kualitas empat eksperimen dan periksa isi cluster yang terbentuk.",
    )
    try:
        metrics = load_table(
            DATA_FILES["metrics"],
            {
                "file",
                "model",
                "algorithm",
                "representation",
                "clusters_scored",
                "noise_percent",
                "documents_scored",
                "silhouette_sample_size",
                "silhouette",
                "calinski_harabasz",
                "davies_bouldin",
            },
        )
    except (OSError, ValueError, UnicodeDecodeError, pd.errors.ParserError) as error:
        show_data_error(error)

    st.markdown(
        '<p class="section-note">Silhouette dan Calinski–Harabasz: semakin tinggi '
        'semakin baik. Davies–Bouldin: semakin rendah semakin baik.</p>',
        unsafe_allow_html=True,
    )
    chart_left, chart_middle, chart_right = st.columns(3)
    with chart_left:
        st.markdown("**Silhouette**")
        st.bar_chart(metrics.set_index("model")[["silhouette"]], horizontal=True)
    with chart_middle:
        st.markdown("**Calinski–Harabasz**")
        st.bar_chart(
            metrics.set_index("model")[["calinski_harabasz"]], horizontal=True
        )
    with chart_right:
        st.markdown("**Davies–Bouldin**")
        st.bar_chart(metrics.set_index("model")[["davies_bouldin"]], horizontal=True)

    st.markdown("#### Metrik evaluasi")
    st.dataframe(metrics.drop(columns=["file"]), hide_index=True, width="stretch")

    st.markdown("#### Jelajahi anggota cluster")
    selected = st.selectbox("Pilih eksperimen", list(CLUSTERING_OPTIONS))
    file_name, _, _ = CLUSTERING_OPTIONS[selected]
    try:
        clustering = load_table(
            DATA_FILES["clustering"] / file_name, {"id", "content", "cluster"}
        )
    except (OSError, ValueError, UnicodeDecodeError, pd.errors.ParserError) as error:
        show_data_error(error)

    cluster_counts = (
        clustering["cluster"].astype(str).value_counts().rename_axis("Cluster").reset_index(name="Jumlah")
    )
    cluster_counts["Persentase"] = (
        cluster_counts["Jumlah"] / len(clustering) * 100
    ).map(lambda value: f"{value:.2f}%")
    cluster_options = cluster_counts["Cluster"].tolist()
    chosen_cluster = st.selectbox(
        "Pilih cluster untuk melihat contoh teks",
        cluster_options,
        format_func=lambda value: "Noise / outlier (-1)"
        if value == "-1"
        else f"Cluster {value}",
    )
    left, right = st.columns([1, 2])
    with left:
        st.dataframe(cluster_counts, hide_index=True, width="stretch")
        st.caption(
            "Pada DBSCAN, cluster -1 merepresentasikan data yang tidak terkelompok "
            "(noise/outlier)."
        )
    with right:
        sample = clustering.loc[
            clustering["cluster"].astype(str) == chosen_cluster,
            ["id", "content", "cluster"],
        ].head(20)
        st.dataframe(sample, hide_index=True, width="stretch")


def dataset_page() -> None:
    hero(
        "Eksplorasi Dataset",
        "Cari ulasan dan telusuri perubahan dari data mentah hingga data berlabel.",
    )
    dataset_choice = st.selectbox(
        "Tahap dataset",
        ["Ulasan mentah", "Teks hasil preprocessing", "Data berlabel"],
    )
    options = {
        "Ulasan mentah": (DATA_FILES["raw"], {"app_name", "content", "score", "at"}),
        "Teks hasil preprocessing": (
            DATA_FILES["cleaned"],
            {"id", "content"},
        ),
        "Data berlabel": (DATA_FILES["labeled"], {"id", "content", "label"}),
    }
    relative_path, required_columns = options[dataset_choice]
    try:
        data = load_table(relative_path, required_columns)
    except (OSError, ValueError, UnicodeDecodeError, pd.errors.ParserError) as error:
        show_data_error(error)

    col1, col2 = st.columns([2, 1])
    with col1:
        query = st.text_input("Cari kata/frasa pada teks")
    with col2:
        rows_per_page = st.selectbox("Baris yang ditampilkan", [25, 50, 100], index=0)

    filtered = data.copy()
    if query.strip():
        filtered = filtered.loc[
            filtered["content"].fillna("").astype(str).str.contains(
                re.escape(query.strip()), case=False, na=False, regex=True
            )
        ]
    if "label" in filtered.columns:
        labels = sorted(filtered["label"].dropna().astype(str).unique())
        chosen_labels = st.multiselect("Filter kategori", labels)
        if chosen_labels:
            filtered = filtered.loc[filtered["label"].astype(str).isin(chosen_labels)]

    st.caption(
        f"Menampilkan {min(len(filtered), rows_per_page):,} dari {len(filtered):,} "
        f"baris yang cocok (total dataset: {len(data):,})."
    )
    st.dataframe(filtered.head(rows_per_page), hide_index=True, width="stretch")
    st.download_button(
        "Unduh hasil filter sebagai CSV",
        data=filtered.to_csv(index=False).encode("utf-8-sig"),
        file_name="hasil_eksplorasi_keluhan.csv",
        mime="text/csv",
    )

    if "label" in data.columns:
        st.markdown("#### Distribusi kategori")
        label_counts = (
            data["label"].value_counts().rename_axis("Kategori").reset_index(name="Jumlah")
        )
        st.bar_chart(label_counts.set_index("Kategori"), horizontal=True)


def prediction_page() -> None:
    hero(
        "Coba Klasifikasi Keluhan",
        "Klasifikasikan teks baru ke salah satu dari 10 kategori keluhan proyek.",
    )
    st.info(
        "Model demo menggunakan konfigurasi Logistic Regression terbaik yang tercatat "
        "di notebook, lalu dilatih ulang pada seluruh dataset berlabel. "
        "Probabilitas adalah estimasi model, bukan kepastian."
    )
    with st.form("complaint_prediction"):
        complaint = st.text_area(
            "Tulis keluhan",
            placeholder="Contoh: Saldo saya terpotong tetapi transaksi dompet digital gagal.",
            height=130,
        )
        submitted = st.form_submit_button("Analisis keluhan", type="primary")

    if not submitted:
        return
    if not complaint.strip():
        st.warning("Masukkan teks keluhan terlebih dahulu.")
        return

    try:
        dictionary_directory = PROJECT_ROOT / "utilities" / "normalization_dictionary"
        stopword_path = PROJECT_ROOT / "utilities" / "indo_stopwords.json"
        dictionary_files = tuple(
            sorted(
                (path.name, path.stat().st_mtime_ns)
                for path in dictionary_directory.glob("*.json")
            )
        )
        if not stopword_path.is_file():
            raise FileNotFoundError(f"File stopword tidak ditemukan: {stopword_path}")
        pattern, stopwords, normalization = load_text_resources(
            str(dictionary_directory),
            str(stopword_path),
            dictionary_files,
            stopword_path.stat().st_mtime_ns,
        )
        prepared = normalize_user_text(complaint, pattern, stopwords, normalization)
        if not prepared:
            st.warning(
                "Teks tidak menyisakan kata setelah preprocessing. Coba masukkan "
                "keluhan yang lebih lengkap."
            )
            return

        dataset_path = PROJECT_ROOT / DATA_FILES["labeled"]
        if not dataset_path.is_file():
            raise FileNotFoundError(f"Dataset berlabel tidak ditemukan: {dataset_path}")
        classifier = train_classifier(
            str(dataset_path),
            dataset_path.stat().st_mtime_ns,
        )
        probabilities = classifier.predict_proba([prepared])[0]
        ranked = sorted(
            zip(classifier.classes_, probabilities),
            key=lambda item: item[1],
            reverse=True,
        )
    except (OSError, ValueError, TypeError, UnicodeDecodeError, pd.errors.ParserError) as error:
        st.error(f"Prediksi tidak dapat dilakukan: {error}")
        return

    predicted_label, confidence = ranked[0]
    st.markdown("#### Hasil prediksi")
    st.metric("Kategori teratas", predicted_label, f"Estimasi probabilitas {confidence:.1%}")
    top_results = pd.DataFrame(
        [
            {"Kategori": label, "Probabilitas": probability}
            for label, probability in ranked[:3]
        ]
    )
    left, right = st.columns([1, 1.4])
    with left:
        st.dataframe(
            top_results.assign(
                Probabilitas=top_results["Probabilitas"].map(
                    lambda value: f"{value:.1%}"
                )
            ),
            hide_index=True,
            width="stretch",
        )
    with right:
        st.bar_chart(top_results.set_index("Kategori"), horizontal=True)
    with st.expander("Lihat teks setelah preprocessing"):
        st.write(prepared)
    st.caption(
        "Model ini dilatih pada seluruh data berlabel untuk fitur demo. "
        "Gunakan metrik holdout notebook pada halaman Beranda untuk menilai "
        "performa generalisasi."
    )


st.sidebar.markdown("## Keluhan ML")
st.sidebar.caption("Eksperimen teks berbahasa Indonesia")
page = st.sidebar.radio(
    "Navigasi",
    ["Ringkasan", "Evaluasi clustering", "Eksplorasi dataset", "Prediksi kategori"],
    label_visibility="collapsed",
)
st.sidebar.markdown("---")
st.sidebar.caption("Sumber data: dataset dan artefak eksperimen pada proyek ini.")

if page == "Ringkasan":
    overview_page()
elif page == "Evaluasi clustering":
    clustering_page()
elif page == "Eksplorasi dataset":
    dataset_page()
else:
    prediction_page()
