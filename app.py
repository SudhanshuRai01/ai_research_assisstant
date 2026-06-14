import streamlit as st

from graph import app

st.set_page_config(
    page_title="Agentic Research Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Agentic AI Research Assistant")
st.markdown(
    "Built using LangGraph + HuggingFace + Streamlit"
)

topic = st.text_input(
    "Enter Research Topic",
    placeholder="Future of Generative AI in Healthcare"
)

if st.button("Generate Report"):

    with st.spinner("Agents are researching..."):

        result = app.invoke(
            {
                "topic": topic
            }
        )

    st.success("Research Completed")

    st.subheader("📄 Final Report")

    st.write(result["report"])

    st.download_button(
        "⬇ Download Report",
        result["report"],
        file_name="research_report.txt"
    )