import streamlit as st
import re
from collections import defaultdict
import heapq
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.probability import FreqDist
from transformers import pipeline
import plotly.express as px
import fitz
import torch

nltk.download("punkt", quiet=True)
nltk.download("stopwords", quiet=True)

@st.cache_resource
def load_summarizer():
    device = 0 if torch.cuda.is_available() else -1
    summarizer = pipeline(
        task="summarization",
        model="facebook/bart-large-cnn",
        framework="pt",
        device=device
    )
    return summarizer

def extract_text_from_pdf(pdf_file):
    try:
        doc = fitz.open(stream=pdf_file.read(), filetype="pdf")
        text = "\n".join([page.get_text("text") for page in doc])
        return text, len(doc)
    except Exception as e:
        st.error(f"Error reading PDF: {e}")
        return None, 0

def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s.,!?;:]", "", text)
    return text.strip()

def extractive_summary(text, num_sentences=3):
    sentences = sent_tokenize(text)
    if len(sentences) <= num_sentences:
        return text

    stop_words = set(stopwords.words("english"))
    words = [w.lower() for w in word_tokenize(text)
             if w.isalnum() and w.lower() not in stop_words]
    freq_dist = FreqDist(words)

    sentence_scores = defaultdict(float)

    for i, sentence in enumerate(sentences):
        words_in_sentence = [w.lower() for w in word_tokenize(sentence) if w.isalnum()]
        for word in words_in_sentence:
            if word in freq_dist:
                sentence_scores[i] += freq_dist[word]
        if words_in_sentence:
            sentence_scores[i] /= len(words_in_sentence)

    top_sentences = heapq.nlargest(
        num_sentences, sentence_scores.items(), key=lambda x: x[1]
    )
    top_sentences.sort(key=lambda x: x[0])

    return " ".join([sentences[i] for i, _ in top_sentences])

def ai_summary(text, max_length=150, min_length=50):
    summarizer = load_summarizer()
    sentences = sent_tokenize(text)

    chunk, chunks, length = [], [], 0

    for sent in sentences:
        length += len(sent.split())
        if length > 400:
            chunks.append(" ".join(chunk))
            chunk = [sent]
            length = len(sent.split())
        else:
            chunk.append(sent)

    if chunk:
        chunks.append(" ".join(chunk))

    summaries = []

    for chunk in chunks:
        if len(chunk.strip()) > 50:
            result = summarizer(
                chunk,
                max_length=max_length,
                min_length=min_length,
                do_sample=False
            )
            summaries.append(result[0]["summary_text"])

    return " ".join(summaries)

def get_text_stats(text):
    sentences = sent_tokenize(text)
    words = word_tokenize(text)
    stop_words = set(stopwords.words("english"))

    content_words = [
        w.lower() for w in words
        if w.isalnum() and w.lower() not in stop_words
    ]

    stats = {
        "Total Characters": len(text),
        "Total Words": len(words),
        "Total Sentences": len(sentences),
        "Average Words per Sentence":
            round(len(words) / len(sentences), 2) if sentences else 0,
        "Unique Words": len(set(content_words))
    }

    freq_dist = FreqDist(content_words)
    most_common = freq_dist.most_common(30)

    return stats, most_common

def create_word_freq_chart(word_freq_data):
    if not word_freq_data:
        return None

    words, frequencies = zip(*word_freq_data)

    fig = px.bar(
        x=list(frequencies),
        y=list(words),
        orientation="h",
        title="Top 30 Most Frequent Words",
        labels={"x": "Frequency", "y": "Words"}
    )

    fig.update_layout(height=400)
    return fig

def main():
    st.set_page_config(
        page_title="PDF Text Summarizer",
        page_icon="📄",
        layout="wide"
    )

    st.title("📄 PDF Text Summarizer (PyTorch Version)")

    st.sidebar.header("⚙ Settings")

    summary_type = st.sidebar.selectbox(
        "Choose Summary Type:",
        ["AI-Powered (BART - PyTorch)", "Extractive (NLTK)"]
    )

    if summary_type == "AI-Powered (BART - PyTorch)":
        max_length = st.sidebar.slider("Max Summary Length", 50, 300, 150)
        min_length = st.sidebar.slider("Min Summary Length", 20, 100, 50)
    else:
        num_sentences = st.sidebar.slider("Number of Sentences", 2, 10, 3)

    show_stats = st.sidebar.checkbox("Show Text Statistics", True)
    show_word_freq = st.sidebar.checkbox("Show Word Frequency Chart", True)

    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")

    if uploaded_file:
        file_details = {
            "Filename": uploaded_file.name,
            "File Size": f"{uploaded_file.size / 1024:.2f} KB"
        }

        st.json(file_details)

        with st.spinner("Extracting text from PDF..."):
            text_content, num_pages = extract_text_from_pdf(uploaded_file)

        if text_content:
            st.success(f"Extracted text from {num_pages} pages")

            cleaned_text = clean_text(text_content)

            col1, col2 = st.columns([2, 1])

            with col1:
                st.subheader("📋 Summary")

                with st.spinner("Generating summary..."):
                    if summary_type == "AI-Powered (BART - PyTorch)":
                        summary = ai_summary(
                            cleaned_text,
                            max_length,
                            min_length
                        )
                    else:
                        summary = extractive_summary(
                            cleaned_text,
                            num_sentences
                        )

                st.text_area("Summary:", summary, height=200)

                st.download_button(
                    "📥 Download Summary",
                    summary,
                    file_name=f"{uploaded_file.name.split('.')[0]}_summary.txt",
                    mime="text/plain"
                )

            with col2:
                if show_stats:
                    st.subheader("📊 Text Statistics")
                    stats, word_freq = get_text_stats(cleaned_text)

                    for k, v in stats.items():
                        st.metric(k, v)

            if show_word_freq:
                st.subheader("📈 Word Frequency Analysis")
                _, word_freq = get_text_stats(cleaned_text)

                chart = create_word_freq_chart(word_freq)
                if chart:
                    st.plotly_chart(chart, use_container_width=True)

            with st.expander("📖 View Original Text"):
                st.text_area("Original Text:", cleaned_text, height=300)

        else:
            st.error("Failed to extract text from PDF.")
    else:
        st.info("Upload a PDF file to get started.")


if __name__ == "__main__":
    main()

st.markdown("""
<style>
.rainbow-text {
    text-align: center;
    padding: 25px 10px;
    font-size: 32px;
    font-weight: 900;
    letter-spacing: 2px;
    background: linear-gradient(
        90deg,
        #ff0000,
        #ff7f00,
        #ffff00,
        #00ff00,
        #00bfff,
        #0000ff,
        #9400d3,
        #ff0000
    );
    background-size: 300% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: rainbow 5s linear infinite;
    filter: drop-shadow(
        0px 0px 8px rgba(255, 0, 150, 0.25)
    );
}

@keyframes rainbow {
    0% {
        background-position: 0% center;
    }
    100% {
        background-position: 300% center;
    }
}
</style>

<div class="rainbow-text">
    ✨ Built with ❤️ by Sarthak Jain ✨
</div>
""", unsafe_allow_html=True)

