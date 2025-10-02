import validators
import streamlit as st
from langchain.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import YoutubeLoader, UnstructuredURLLoader

### Streamlit app
st.set_page_config(page_title="Langchain: Summarize Text from YT or Website", page_icon="🦜")
st.title("🦜Langchain: Summarize Text From YT or Website")
st.subheader("Summarize URL")

### Get the Groq API key and URL (YT, Website) to be summarized
with st.sidebar:
    groq_api_key = st.text_input("Groq API Key", value="", type="password")

generic_url = st.text_input("URL", label_visibility="collapsed")

## Gemma model using Groq API
llm = ChatGroq(model="gemma2-9b-it", groq_api_key=groq_api_key)

prompt_template = """
Provide a summary of the following content in around 300 words:

Content: {text}
"""

prompt = PromptTemplate(template=prompt_template, input_variables=["text"])

if st.button("Summarize the content from YT or Website"):
    ## Validate all the input
    if not groq_api_key.strip() or not generic_url.strip():
        st.error("Please provide the API key and a URL to get started.")
    elif not validators.url(generic_url):
        st.error("Please enter a valid URL (either a YouTube video or a website).")
    else:
        try:
            with st.spinner("Fetching and summarizing content..."):
                ### Loading the website or YouTube video data
                if "youtube.com" in generic_url:
                    loader = YoutubeLoader.from_youtube_url(generic_url, add_video_info=True)
                else:
                    loader = UnstructuredURLLoader(
                        urls=[generic_url],
                        ssl_verify=False,
                        headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS x 13_5_1) AppleWebkit/537.36 (KHTML, like Gecko) Chrome/116.0.0.0 Safari/537.36"}
                    )
                docs = loader.load()

                ## Chain for summarization
                chain = load_summarize_chain(llm, chain_type="stuff", prompt=prompt)
                result = chain.invoke(docs)

                st.success("✅ Summary Generated Successfully!")
                summary = result["output_text"] if isinstance(result, dict) else result
                st.text_area("Summary", summary, height=400)

        except Exception as e:
            st.error(f"Exception: {e}")
