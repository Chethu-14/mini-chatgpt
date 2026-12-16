
import streamlit as st
import torch

from model import GPTLanguageModel

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Mini GPT | AI Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

device = "cuda" if torch.cuda.is_available() else "cpu"

# --------------------------------
# CUSTOM PROFESSIONAL CSS
# --------------------------------

st.markdown("""
<style>

.stApp {
    background: #E8EEF7;
}

[data-testid="stSidebar"] {
    background: #172033;
}

[data-testid="stSidebar"] * {
    color: #f1f5f9;
}

.main .block-container {
    max-width: 1050px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.hero {
    background: linear-gradient(120deg, #172554, #3449a8);
    padding: 28px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 30px;
    margin-bottom: 5px;
}

.hero p {
    color: #dbeafe;
    font-size: 14px;
}

.status-card {
    background: white;
    padding: 17px;
    border: 1px solid #e5e7eb;
    border-radius: 13px;
    margin-bottom: 15px;
}

.status-label {
    color: #64748b;
    font-size: 12px;
}

.status-value {
    color: #172033;
    font-size: 20px;
    font-weight: 700;
}

div[data-testid="stChatMessage"] {
    background: white;
    border: 1px solid #e9edf5;
    border-radius: 14px;
    padding: 12px;
    margin-bottom: 12px;
}

.stChatInput {
    border-radius: 14px;
}

div.stButton > button {
    border-radius: 9px;
    font-weight: 600;
}

.footer {
    text-align: center;
    color: #94a3b8;
    font-size: 12px;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------
# LOAD TRAINED GPT MODEL
# --------------------------------

@st.cache_resource
def load_model():

    checkpoint = torch.load(
        "models/mini_gpt.pth",
        map_location=device,
        weights_only=False
    )

    chars = checkpoint["chars"]
    vocab_size = checkpoint["vocab_size"]

    stoi = {ch: i for i, ch in enumerate(chars)}

    model = GPTLanguageModel(vocab_size).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model, stoi, chars, vocab_size


try:
    model, stoi, chars, vocab_size = load_model()
    model_loaded = True

except Exception as error:
    model_loaded = False
    st.error(f"Unable to load model: {error}")


# --------------------------------
# SIDEBAR
# --------------------------------

with st.sidebar:

    st.markdown(
        "<h2>🤖 Mini GPT</h2>",
        unsafe_allow_html=True
    )

    st.caption("Your AI workspace")

    st.divider()

    if st.button("＋  New Conversation", use_container_width=True):

        st.session_state.messages = []
        st.rerun()

    st.markdown("### WORKSPACE")

    st.markdown("💬  AI Assistant")

    st.divider()

    st.markdown("### MODEL INFORMATION")

    st.caption("Architecture")
    st.write("GPT Transformer")

    st.caption("Framework")
    st.write("PyTorch")

    st.caption("Device")
    st.write(device.upper())

    if model_loaded:
        st.caption("Model status")
        st.success("Loaded successfully")

        st.caption("Vocabulary size")
        st.write(vocab_size)

    else:
        st.error("Model unavailable")

    st.divider()

    st.caption("MINI GPT · VERSION 1.0")

    st.caption("Built with Python and PyTorch")


# --------------------------------
# MAIN HEADER
# --------------------------------

st.markdown("""
<div class="hero">
    <h1>Welcome to Mini GPT 👋</h1>
    <p>
        Your personal AI assistant, powered by a
        custom-built GPT Transformer using PyTorch.
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------
# MODEL STATUS CARDS
# --------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="status-card">
        <div class="status-label">AI MODEL</div>
        <div class="status-value">Mini GPT</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="status-card">
        <div class="status-label">FRAMEWORK</div>
        <div class="status-value">PyTorch</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="status-card">
        <div class="status-label">COMPUTE DEVICE</div>
        <div class="status-value">{device.upper()}</div>
    </div>
    """, unsafe_allow_html=True)


# --------------------------------
# CHAT SESSION
# --------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# --------------------------------
# WELCOME SCREEN
# --------------------------------

if not st.session_state.messages:

    st.markdown(
        "<h3 style='text-align:center;color:#172033;'>"
        "How can I help you today?</h3>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='text-align:center;color:#64748b;'>"
        "Start a conversation with your custom GPT model."
        "</p>",
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        st.info("💡 Learn about Artificial Intelligence")

    with col2:
        st.info("💻 Explore Python and Machine Learning")


# --------------------------------
# DISPLAY CHAT HISTORY
# --------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# --------------------------------
# GENERATE RESPONSE
# --------------------------------

if prompt := st.chat_input("Message Mini GPT..."):

    if not model_loaded:
        st.error("Model is not available.")

    else:

        with st.chat_message("user"):
            st.markdown(prompt)

        st.session_state.messages.append({
            "role": "user",
            "content": prompt
        })

        unknown_chars = [
            ch for ch in prompt if ch not in stoi
        ]

        if unknown_chars:

            response = (
                "Some characters in your message are "
                "not included in my current vocabulary. "
                "Please try simpler text."
            )

        else:

            context = torch.tensor(
                [[stoi[ch] for ch in prompt]],
                dtype=torch.long,
                device=device
            )

            with st.chat_message("assistant"):

                with st.spinner("Mini GPT is generating..."):

                    with torch.no_grad():

                        generated = model.generate(
                            context,
                            max_new_tokens=150
                        )

                    generated_text = ''.join(
                        chars[i] for i in generated[0].tolist()
                    )

                    response = generated_text[len(prompt):]

                st.markdown(response)

        if unknown_chars:
            with st.chat_message("assistant"):
                st.warning(response)

        st.session_state.messages.append({
            "role": "assistant",
            "content": response
        })


# --------------------------------
# FOOTER
# --------------------------------

st.markdown("""
<div class="footer">
    Mini GPT | Custom Transformer Architecture |
    Built using Python & PyTorch
</div>
""", unsafe_allow_html=True)
