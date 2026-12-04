
import streamlit as st
import pandas as pd
import requests

st.set_page_config(page_title="AI API Discovery Platform", page_icon="🤖", layout="wide")
OPENROUTER_URL = "https://openrouter.ai/api/v1/models"
HF_URL = "https://huggingface.co/api/models"

PROVIDERS = [
    {"Provider":"Google AI Studio / Gemini","Type":"Commercial API","Key page":"https://aistudio.google.com/apikey","Docs":"https://ai.google.dev/gemini-api/docs"},
    {"Provider":"OpenAI","Type":"Commercial API","Key page":"https://platform.openai.com/api-keys","Docs":"https://platform.openai.com/docs"},
    {"Provider":"Groq","Type":"Hosted inference","Key page":"https://console.groq.com/keys","Docs":"https://console.groq.com/docs"},
    {"Provider":"OpenRouter","Type":"Multi-provider API","Key page":"https://openrouter.ai/keys","Docs":"https://openrouter.ai/docs"},
    {"Provider":"Hugging Face","Type":"Model hub / Inference","Key page":"https://huggingface.co/settings/tokens","Docs":"https://huggingface.co/docs"},
    {"Provider":"Cohere","Type":"Commercial API","Key page":"https://dashboard.cohere.com/api-keys","Docs":"https://docs.cohere.com/"},
    {"Provider":"Cloudflare Workers AI","Type":"Hosted inference","Key page":"https://dash.cloudflare.com/","Docs":"https://developers.cloudflare.com/workers-ai/"},
    {"Provider":"NVIDIA Build / NIM","Type":"Hosted inference","Key page":"https://build.nvidia.com/","Docs":"https://docs.nvidia.com/nim/"},
    {"Provider":"Mistral AI","Type":"Commercial API","Key page":"https://console.mistral.ai/api-keys/","Docs":"https://docs.mistral.ai/"},
    {"Provider":"Together AI","Type":"Hosted inference","Key page":"https://api.together.ai/settings/api-keys","Docs":"https://docs.together.ai/"},
    {"Provider":"Fireworks AI","Type":"Hosted inference","Key page":"https://fireworks.ai/account/api-keys","Docs":"https://docs.fireworks.ai/"},
    {"Provider":"DeepSeek","Type":"Commercial API","Key page":"https://platform.deepseek.com/api_keys","Docs":"https://api-docs.deepseek.com/"}
]

def fetch_openrouter():
    r = requests.get(OPENROUTER_URL, timeout=30)
    r.raise_for_status()
    rows = []
    for x in r.json().get("data", []):
        p = x.get("pricing") or {}
        rows.append({"Source":"OpenRouter","Model":x.get("name") or x.get("id"),
                     "Model ID":x.get("id"),"Context Length":x.get("context_length"),
                     "Prompt Price":p.get("prompt"),"Completion Price":p.get("completion"),
                     "Architecture":(x.get("architecture") or {}).get("architecture"),
                     "Model URL":"https://openrouter.ai/"+str(x.get("id",""))})
    return pd.DataFrame(rows)

def fetch_huggingface(limit=100):
    r = requests.get(HF_URL, params={"sort":"downloads","direction":"-1","limit":limit,"full":"true"}, timeout=30)
    r.raise_for_status()
    rows = []
    for x in r.json():
        mid = x.get("id") or x.get("modelId")
        card = x.get("cardData") or {}
        rows.append({"Source":"Hugging Face","Model":mid,"Model ID":mid,
                     "Downloads":x.get("downloads"),"Likes":x.get("likes"),
                     "Pipeline":x.get("pipeline_tag"),"License":card.get("license"),
                     "Model URL":("https://huggingface.co/"+mid) if mid else None})
    return pd.DataFrame(rows)

@st.cache_data(ttl=900, show_spinner=False)
def load_catalog():
    frames, errors = [], []
    for label, fn in [("OpenRouter", fetch_openrouter), ("Hugging Face", fetch_huggingface)]:
        try:
            frames.append(fn())
        except Exception as exc:
            errors.append(f"{label}: {exc}")
    catalog = pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()
    return catalog, errors

st.title("🤖 AI API Discovery Platform")
st.write("Explore AI API providers and public model catalogs in one dashboard.")
st.info("This app lists provider links and public model metadata. It cannot find or reveal other people's API keys. Create your own key on the provider's official site.")

page = st.sidebar.radio("Navigation", ["Dashboard","API Providers","Model Explorer","My API Keys","About"])
if st.sidebar.button("🔄 Refresh catalogs"):
    st.cache_data.clear()
    st.rerun()

if page == "Dashboard":
    catalog, errors = load_catalog()
    a,b,c = st.columns(3)
    a.metric("Provider listings", len(PROVIDERS))
    b.metric("Discovered model records", len(catalog))
    c.metric("Catalog sources", catalog["Source"].nunique() if not catalog.empty else 0)
    st.markdown("**Catalog sources:** [OpenRouter](https://openrouter.ai/models) · [Hugging Face](https://huggingface.co/models)")
    if errors: st.warning("Some catalogs could not load: " + " | ".join(errors))
    if not catalog.empty: st.dataframe(catalog.head(15), use_container_width=True)

elif page == "API Providers":
    st.subheader("AI API provider directory")
    providers_df = pd.DataFrame(PROVIDERS)
    q = st.text_input("Search providers")
    if q:
        mask = providers_df.astype(str).apply(lambda col: col.str.contains(q, case=False, na=False)).any(axis=1)
        providers_df = providers_df[mask]
    st.dataframe(providers_df, use_container_width=True, hide_index=True,
                 column_config={"Key page":st.column_config.LinkColumn("Get API key"),
                                "Docs":st.column_config.LinkColumn("Documentation")})
    st.caption("Curated starter directory, not an exhaustive list of all API providers.")

elif page == "Model Explorer":
    st.subheader("Dynamic public model catalogs")
    catalog, errors = load_catalog()
    if errors: st.warning("Catalog warnings: " + " | ".join(errors))
    if catalog.empty:
        st.error("No catalog data loaded. Check internet access and refresh.")
    else:
        source = st.selectbox("Source", ["All"] + sorted(catalog["Source"].dropna().unique().tolist()))
        q = st.text_input("Search models", placeholder="llama, mistral, gemini...")
        result = catalog.copy()
        if source != "All": result = result[result["Source"] == source]
        if q:
            cols = [c for c in ["Model","Model ID","Pipeline","Architecture","License"] if c in result.columns]
            mask = pd.Series(False, index=result.index)
            for col in cols: mask |= result[col].fillna("").astype(str).str.contains(q, case=False, regex=False)
            result = result[mask]
        st.metric("Matching records", len(result))
        st.dataframe(result, use_container_width=True, hide_index=True,
                     column_config={"Model URL":st.column_config.LinkColumn("Open model")})
        st.download_button("Download filtered results (CSV)", result.to_csv(index=False).encode("utf-8"),
                           "ai_model_catalog.csv", "text/csv")
        st.caption("A free or open-weight model is not automatically a free hosted API. Check license, provider pricing, and access requirements.")

elif page == "My API Keys":
    st.subheader("🔐 Personal API key manager")
    st.warning("Demo only: keys are kept in this Streamlit session. Do not use this as production multi-user secret storage.")
    if "my_api_keys" not in st.session_state: st.session_state.my_api_keys = {}
    names = [p["Provider"] for p in PROVIDERS]
    selected = st.selectbox("Provider", names)
    secret = st.text_input("Paste your own API key", type="password")
    if st.button("Add / Update key"):
        if secret.strip():
            st.session_state.my_api_keys[selected] = secret.strip()
            st.success("Key stored in this session.")
            st.rerun()
        else: st.error("Enter a key first.")
    keys = st.session_state.my_api_keys
    if keys:
        safe = []
        for name, value in keys.items():
            masked = value[:3] + "*" * max(4,len(value)-7) + value[-4:] if len(value)>8 else "*"*len(value)
            safe.append({"Provider":name,"Masked key":masked})
        st.dataframe(pd.DataFrame(safe), use_container_width=True, hide_index=True)
        remove_name = st.selectbox("Choose key to remove", list(keys))
        if st.button("Remove selected key"):
            del st.session_state.my_api_keys[remove_name]
            st.success("Removed from this session.")
            st.rerun()
    else: st.info("No keys added in this session.")

else:
    st.subheader("About this project")
    st.markdown("""
    - **Provider:** company or platform offering an API.
    - **Model:** model listed by a hub or inference platform.
    - **Open-source/open-weight:** determined by model license and distribution terms.
    - **Free API:** a provider pricing/access condition, not implied by an open model.
    - **API key:** private credential created by you through the provider.
    """)
