"""Aplikasi Streamlit: Chatbot QA Berita Indonesia.

Layer UI murni (ARCHITECTURE.md §3) — seluruh logika ML berada di package
``preprocessing``, ``retriever``, ``inference``, dan ``evaluation``.
Training TIDAK dipanggil dari sini (Dependency Rule §8); jalankan terpisah:

    uv run python -m training.train
    uv run python -m evaluation.evaluate_model

Menjalankan aplikasi:

    uv run streamlit run app/streamlit_app.py
"""

import logging
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Root proyek harus ada di sys.path karena Streamlit hanya menambahkan
# folder app/ saat dijalankan dengan `streamlit run app/streamlit_app.py`.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config.model import DOC_STRIDE, MAX_LENGTH, MODEL_NAME  # noqa: E402
from config.path import ARTICLES_CSV, BEST_MODEL_DIR, ensure_directories  # noqa: E402
from config.settings import (  # noqa: E402
    MIN_CONFIDENCE_THRESHOLD,
    TARGET_MIN_ARTICLES,
    TARGET_MIN_QA_PAIRS,
    TOP_K_RETRIEVAL,
    configure_logging,
)
from evaluation.reporting import (  # noqa: E402
    load_eval_predictions,
    load_eval_results,
    load_metrics_history,
    load_training_history,
)
from inference.pipeline import ChatbotPipeline  # noqa: E402
from preprocessing.dataset_builder import DatasetBuilder  # noqa: E402
from preprocessing.exceptions import ParserError  # noqa: E402
from preprocessing.pipeline import DatasetPipeline  # noqa: E402
from preprocessing.qa_store import QAStore  # noqa: E402
from scraper.exceptions import ScraperError  # noqa: E402

configure_logging()
ensure_directories()
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Chatbot QA Berita Indonesia",
    page_icon="QA",
    layout="wide",
    initial_sidebar_state="expanded",
)

_CONTENT_PREVIEW_CHARS = 80


def init_state() -> None:
    """Inisialisasi session state percakapan chatbot."""
    st.session_state.setdefault(
        "chat_history",
        [
            {
                "role": "assistant",
                "content": (
                    "Halo! Ajukan pertanyaan tentang isi artikel berita yang "
                    "sudah ada di dataset."
                ),
            }
        ],
    )


def _file_mtime(path: Path) -> float:
    """Ambil mtime file/folder sebagai kunci cache (0.0 jika belum ada)."""
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_resource(show_spinner=False)
def get_pipeline(articles_mtime: float, model_mtime: float) -> ChatbotPipeline:
    """Bangun pipeline chatbot; di-cache sampai dataset/model berubah.

    Args:
        articles_mtime: mtime ``articles.csv`` (kunci invalidasi cache).
        model_mtime: mtime ``models/best_model/`` (kunci invalidasi cache).

    Returns:
        :class:`ChatbotPipeline` siap pakai.
    """
    logger.info(
        "Membangun pipeline (articles_mtime=%s, model_mtime=%s)",
        articles_mtime,
        model_mtime,
    )
    return ChatbotPipeline.build()


def load_articles_df() -> pd.DataFrame:
    """Muat articles.csv sebagai DataFrame (kosong bila belum ada)."""
    return DatasetBuilder().load_articles()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------


def render_sidebar(articles: pd.DataFrame, qa_store: QAStore) -> None:
    """Tampilkan status dataset, progres anotasi, dan status model."""
    n_pairs, n_annotated = qa_store.stats()
    with st.sidebar:
        st.header("Status Proyek")
        st.metric("Artikel di dataset", f"{len(articles)} / target {TARGET_MIN_ARTICLES}+")
        st.metric("QA pairs teranotasi", f"{n_pairs} / target {TARGET_MIN_QA_PAIRS}+")

        st.divider()
        st.caption("Model")
        if BEST_MODEL_DIR.exists():
            st.success("Model fine-tuned tersedia (models/best_model/).")
        else:
            st.warning(
                "Belum ada model fine-tuned. Jalankan:\n\n"
                "`uv run python -m training.train`"
            )

        st.divider()
        with st.expander("Konfigurasi aktif"):
            st.write(f"**Model:** `{MODEL_NAME}`")
            st.write(f"**Max length / stride:** {MAX_LENGTH} / {DOC_STRIDE}")
            st.write(f"**Top-k retrieval:** {TOP_K_RETRIEVAL}")
            st.write(f"**Threshold confidence:** {MIN_CONFIDENCE_THRESHOLD}")

        if st.button("Muat ulang model & index", width="stretch"):
            st.cache_resource.clear()
            st.rerun()


# ---------------------------------------------------------------------------
# Tab Dataset
# ---------------------------------------------------------------------------


def render_dataset_tab(articles: pd.DataFrame) -> None:
    """Tab pembuatan dataset: URL Kompas → scraping → cleaning → articles.csv."""
    st.subheader("Buat Dataset dari URL Berita Kompas")
    st.caption(
        "Tempel satu atau beberapa URL artikel Kompas (satu per baris). "
        "HTML mentah disimpan ke data/raw/html/, hasil bersih ke articles.csv."
    )

    with st.form("dataset_form", clear_on_submit=False):
        urls_text = st.text_area(
            "URL berita (satu per baris)",
            placeholder="https://nasional.kompas.com/read/2026/07/10/contoh-artikel",
            height=120,
        )
        submitted = st.form_submit_button("Proses URL", type="primary", width="stretch")

    if submitted:
        urls = [line.strip() for line in urls_text.splitlines() if line.strip()]
        if not urls:
            st.warning("Masukkan minimal satu URL berita.")
        else:
            _process_urls(urls)
            st.rerun()

    st.divider()
    if articles.empty:
        st.info("Dataset masih kosong. Proses URL untuk mulai mengisi articles.csv.")
        return

    st.markdown(f"#### Isi Dataset ({len(articles)} artikel)")
    preview = articles.copy()
    preview["panjang_konten"] = preview["content"].str.len()
    preview["cuplikan"] = preview["content"].str.slice(0, _CONTENT_PREVIEW_CHARS) + "..."
    st.dataframe(
        preview[
            ["article_id", "title", "category", "publish_date", "panjang_konten", "cuplikan"]
        ],
        width="stretch",
        hide_index=True,
    )

    selected = st.selectbox(
        "Lihat isi lengkap artikel",
        options=articles["article_id"].tolist(),
        format_func=lambda aid: _article_label(articles, aid),
        key="dataset_view_select",
    )
    row = articles.loc[articles["article_id"] == selected].iloc[0]
    st.text_area(
        "Isi artikel",
        value=str(row["content"]),
        height=300,
        disabled=True,
        key="dataset_view_content",
    )


def _process_urls(urls: list[str]) -> None:
    """Jalankan dataset pipeline untuk setiap URL dengan progres per tahap."""
    pipeline = DatasetPipeline()
    n_success = 0
    for url in urls:
        with st.status(f"Memproses {url}", expanded=True) as status:
            try:
                article = pipeline.run(url, on_step=st.write)
                status.update(
                    label=f"Selesai: {article.title}", state="complete", expanded=False
                )
                n_success += 1
            except (ScraperError, ParserError) as exc:
                logger.error("Gagal memproses %s: %s", url, exc)
                status.update(label=f"Gagal: {url}", state="error", expanded=True)
                st.error(str(exc))
    if n_success:
        st.success(f"{n_success} dari {len(urls)} URL berhasil diproses.")


def _article_label(articles: pd.DataFrame, article_id: str) -> str:
    """Label dropdown: judul + cuplikan konten (CLAUDE.md §1)."""
    row = articles.loc[articles["article_id"] == article_id].iloc[0]
    preview = str(row["content"])[:_CONTENT_PREVIEW_CHARS].replace("\n", " ")
    return f"{row['title']} — {preview}..."


# ---------------------------------------------------------------------------
# Tab Anotasi (CLAUDE.md §1)
# ---------------------------------------------------------------------------


def render_annotation_tab(articles: pd.DataFrame, qa_store: QAStore) -> None:
    """Tab anotasi manual QA: pilih artikel, ketik question + answer persis."""
    st.subheader("Anotasi QA Manual")
    st.caption(
        "answer_start dihitung otomatis dari posisi teks jawaban di dalam "
        "artikel — jawaban harus disalin persis dari isi artikel."
    )

    if articles.empty:
        st.info("Buat dataset artikel dulu di tab Dataset sebelum anotasi.")
        return

    n_pairs, n_annotated = qa_store.stats()
    metric_cols = st.columns(3)
    metric_cols[0].metric("QA pairs tersimpan", n_pairs)
    metric_cols[1].metric("Artikel teranotasi", f"{n_annotated} dari {len(articles)}")
    metric_cols[2].metric("Target", f"{TARGET_MIN_QA_PAIRS}+ pairs")
    st.progress(min(n_pairs / TARGET_MIN_QA_PAIRS, 1.0))
    st.caption(f"{n_pairs} QA pairs tersimpan dari {n_annotated} artikel.")

    article_id = st.selectbox(
        "Pilih artikel",
        options=articles["article_id"].tolist(),
        format_func=lambda aid: _article_label(articles, aid),
        key="annotation_select",
    )
    row = articles.loc[articles["article_id"] == article_id].iloc[0]
    content = str(row["content"])

    left, right = st.columns([1.1, 0.9])
    with left:
        st.markdown("#### Isi Artikel (read-only)")
        st.text_area(
            "Konten artikel",
            value=content,
            height=420,
            disabled=True,
            label_visibility="collapsed",
            key=f"annotation_content_{article_id}",
        )

    with right:
        st.markdown("#### Tambah Pasangan QA")
        with st.form("annotation_form", clear_on_submit=True):
            question = st.text_input(
                "Pertanyaan", placeholder="Contoh: Kapan program tersebut dimulai?"
            )
            answer = st.text_area(
                "Teks jawaban (salin persis dari artikel)",
                placeholder="Salin substring persis dari isi artikel di sebelah kiri.",
                height=100,
            )
            saved = st.form_submit_button("Simpan", type="primary", width="stretch")

        if saved:
            try:
                answer_start = qa_store.append(article_id, question, answer, content)
                st.success(f"Tersimpan ke qa.csv (answer_start={answer_start}).")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

        existing = qa_store.load()
        article_qa = existing.loc[existing["article_id"] == article_id]
        st.markdown(f"#### QA Artikel Ini ({len(article_qa)})")
        if article_qa.empty:
            st.caption("Belum ada QA untuk artikel ini. Minimal 3 per artikel.")
        else:
            st.dataframe(
                article_qa[["question", "answer", "answer_start"]],
                width="stretch",
                hide_index=True,
            )


# ---------------------------------------------------------------------------
# Tab Chatbot
# ---------------------------------------------------------------------------


def render_chatbot_tab(articles: pd.DataFrame) -> None:
    """Tab chatbot: pertanyaan → retriever TF-IDF → IndoBERT QA → jawaban."""
    st.subheader("Chatbot Question Answering")
    st.caption(
        f"Retriever mengambil top-{TOP_K_RETRIEVAL} artikel, model memilih "
        "jawaban dengan skor tertinggi dari seluruh context dan window."
    )

    if articles.empty:
        st.info("Buat dataset artikel dulu di tab Dataset sebelum bertanya.")
        return

    with st.spinner("Memuat model dan index retriever (pertama kali bisa lama)..."):
        pipeline = get_pipeline(
            _file_mtime(ARTICLES_CSV), _file_mtime(BEST_MODEL_DIR)
        )

    if not pipeline.model.is_finetuned:
        st.warning(
            "Model belum di-fine-tune — jawaban memakai bobot dasar IndoBERT "
            "dengan head QA acak, sehingga belum bermakna. Jalankan "
            "`uv run python -m training.train` lalu klik 'Muat ulang model & "
            "index' di sidebar."
        )

    chat_box = st.container(height=430)
    with chat_box:
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.write(message["content"])
                if "confidence" in message:
                    st.progress(min(max(message["confidence"], 0.0), 1.0))
                    st.caption(f"Confidence: {message['confidence']:.1%}")
                if message.get("source_title"):
                    st.caption(
                        f"Sumber: [{message['source_title']}]({message['source_url']}) "
                        f"(skor retrieval {message['retrieval_score']:.3f})"
                    )

    question = st.chat_input("Tanyakan isi artikel di dataset...")
    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.spinner("Mencari jawaban..."):
            response = pipeline.ask(question)
        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": response.answer,
                "confidence": response.confidence,
                "source_title": response.source_title if response.found else "",
                "source_url": response.source_url if response.found else "",
                "retrieval_score": response.retrieval_score,
            }
        )
        st.rerun()


# ---------------------------------------------------------------------------
# Tab Evaluasi
# ---------------------------------------------------------------------------


def render_evaluation_tab() -> None:
    """Tab evaluasi: kurva loss, EM/F1, dan tabel prediksi validation set."""
    st.subheader("Evaluasi Model")

    history = load_training_history()
    results = load_eval_results()
    metrics_history = load_metrics_history()
    predictions = load_eval_predictions()

    if history.empty and results is None:
        st.info(
            "Belum ada hasil training/evaluasi. Jalankan dari terminal:\n\n"
            "1. `uv run python -m training.train`\n"
            "2. `uv run python -m evaluation.evaluate_model`\n\n"
            "Hasilnya otomatis tampil di sini."
        )
        return

    if results is not None:
        cols = st.columns(3)
        cols[0].metric("Exact Match", f"{results['exact_match']:.1f}%")
        cols[1].metric("F1 Score", f"{results['f1']:.1f}%")
        cols[2].metric("Contoh validasi", results["n_validation_examples"])
    else:
        st.info(
            "EM/F1 belum dihitung — jalankan "
            "`uv run python -m evaluation.evaluate_model`."
        )

    if not history.empty:
        st.markdown("#### Kurva Loss per Epoch")
        st.line_chart(
            history.set_index("epoch")[["training_loss", "validation_loss"]],
            width="stretch",
        )

    if not metrics_history.empty:
        st.markdown("#### Kurva EM / F1 per Epoch")
        st.line_chart(
            metrics_history.set_index("epoch")[["exact_match", "f1"]],
            width="stretch",
        )

    if not predictions.empty:
        st.markdown("#### Prediksi vs Gold Answer (Validation Set)")
        st.dataframe(
            predictions[["question", "gold_answer", "predicted_answer", "exact_match"]],
            width="stretch",
            hide_index=True,
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    """Susun seluruh halaman aplikasi."""
    init_state()
    articles = load_articles_df()
    qa_store = QAStore()
    render_sidebar(articles, qa_store)

    st.title("Chatbot QA Berita Indonesia")
    st.write(
        "Fine-tuning IndoBERT Question Answering pada artikel Kompas: buat "
        "dataset dari URL, anotasi QA manual, latih model, lalu tanya jawab "
        "dengan retriever TF-IDF."
    )

    tabs = st.tabs(["Dataset", "Anotasi", "Chatbot", "Evaluasi"])
    with tabs[0]:
        render_dataset_tab(articles)
    with tabs[1]:
        render_annotation_tab(articles, qa_store)
    with tabs[2]:
        render_chatbot_tab(articles)
    with tabs[3]:
        render_evaluation_tab()


if __name__ == "__main__":
    main()
