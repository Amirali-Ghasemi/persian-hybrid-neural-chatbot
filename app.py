
# app.py - Persian Hybrid Neural Chatbot
# BiLSTM Encoder + GRU Decoder + Bahdanau Attention

import json
import re
from pathlib import Path

import numpy as np
import tensorflow as tf
import streamlit as st

from hazm import Normalizer, WordTokenizer


# ============================================================
# 1. Application Configuration
# ============================================================

st.set_page_config(
    page_title="Persian Hybrid Neural Chatbot",
    page_icon="🤖",
    layout="centered"
)

PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

WEIGHTS_PATH = ARTIFACTS_DIR / "best_model.weights.h5"
VOCAB_PATH = ARTIFACTS_DIR / "vocabulary.json"
CONFIG_PATH = ARTIFACTS_DIR / "config.json"


# ============================================================
# 2. Bahdanau Attention
# ============================================================

class BahdanauAttention(tf.keras.layers.Layer):

    def __init__(self, units, **kwargs):

        super().__init__(**kwargs)

        self.encoder_projection = tf.keras.layers.Dense(
            units,
            use_bias=False
        )

        self.decoder_projection = tf.keras.layers.Dense(
            units,
            use_bias=False
        )

        self.score_projection = tf.keras.layers.Dense(
            1,
            use_bias=False
        )

    def call(self, query, values, encoder_mask=None):

        query = tf.expand_dims(query, axis=1)

        score = self.score_projection(
            tf.nn.tanh(
                self.encoder_projection(values)
                + self.decoder_projection(query)
            )
        )

        if encoder_mask is not None:

            mask = encoder_mask[:, :, tf.newaxis]

            score = tf.where(
                mask,
                score,
                tf.cast(-1e9, score.dtype)
            )

        attention_weights = tf.nn.softmax(
            score,
            axis=1
        )

        context_vector = tf.reduce_sum(
            attention_weights * values,
            axis=1
        )

        attention_weights = tf.squeeze(
            attention_weights,
            axis=-1
        )

        return context_vector, attention_weights


# ============================================================
# 3. Original Hybrid Seq2Seq Architecture
# ============================================================

class HybridSeq2Seq(tf.keras.Model):

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        encoder_units,
        decoder_units,
        pad_id
    ):

        super().__init__()

        self.pad_id = pad_id

        # Shared Embedding Layer
        self.embedding = tf.keras.layers.Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            mask_zero=True,
            name="shared_embedding"
        )

        # Bidirectional LSTM Encoder
        self.encoder = tf.keras.layers.Bidirectional(
            tf.keras.layers.LSTM(
                encoder_units,
                return_sequences=True,
                return_state=True
            ),
            merge_mode="concat",
            name="bilstm_encoder"
        )

        # State Bridge
        self.state_bridge = tf.keras.layers.Dense(
            decoder_units,
            activation="tanh",
            name="state_bridge"
        )

        # Bahdanau Attention
        self.attention = BahdanauAttention(
            decoder_units,
            name="bahdanau_attention"
        )

        # GRU Decoder
        self.decoder_cell = tf.keras.layers.GRUCell(
            decoder_units,
            name="gru_decoder"
        )

        # Vocabulary Output Layer
        self.output_projection = tf.keras.layers.Dense(
            vocab_size,
            name="output_projection"
        )


    def encode(self, encoder_token_ids, training=False):

        encoder_mask = tf.not_equal(
            encoder_token_ids,
            self.pad_id
        )

        embedded_inputs = self.embedding(
            encoder_token_ids
        )

        (
            encoder_outputs,
            forward_h,
            forward_c,
            backward_h,
            backward_c
        ) = self.encoder(
            embedded_inputs,
            mask=encoder_mask,
            training=training
        )

        # Combine both directional hidden states
        combined_state = tf.concat(
            [forward_h, backward_h],
            axis=-1
        )

        # Initialize the decoder
        decoder_initial_state = self.state_bridge(
            combined_state
        )

        return (
            encoder_outputs,
            decoder_initial_state,
            encoder_mask
        )


    def decode_step(
        self,
        token_ids,
        decoder_state,
        encoder_outputs,
        encoder_mask,
        training=False
    ):

        # Embed the previous token
        token_embedding = self.embedding(token_ids)

        # Calculate attention context
        context_vector, attention_weights = self.attention(
            decoder_state,
            encoder_outputs,
            encoder_mask
        )

        # Combine embedding and context
        decoder_input = tf.concat(
            [token_embedding, context_vector],
            axis=-1
        )

        # Run one GRU decoding step
        decoder_output, new_states = self.decoder_cell(
            decoder_input,
            states=[decoder_state],
            training=training
        )

        new_decoder_state = new_states[0]

        # Predict vocabulary logits
        logits = self.output_projection(
            tf.concat(
                [decoder_output, context_vector],
                axis=-1
            )
        )

        return (
            logits,
            new_decoder_state,
            attention_weights
        )


    def _run_decoder(
        self,
        encoder_token_ids,
        decoder_token_ids,
        training=False,
        collect_attention=False
    ):

        (
            encoder_outputs,
            decoder_state,
            encoder_mask
        ) = self.encode(
            encoder_token_ids,
            training=training
        )

        decoder_steps = decoder_token_ids.shape[1]

        if decoder_steps is None:
            raise ValueError("Decoder sequence length must be fixed.")

        logits_history = []
        attention_history = []

        for step in range(decoder_steps):

            step_logits, decoder_state, step_attention = self.decode_step(
                decoder_token_ids[:, step],
                decoder_state,
                encoder_outputs,
                encoder_mask,
                training=training
            )

            logits_history.append(step_logits)

            if collect_attention:
                attention_history.append(step_attention)

        logits = tf.stack(
            logits_history,
            axis=1
        )

        if collect_attention:

            attention_history = tf.stack(
                attention_history,
                axis=1
            )

            return logits, attention_history

        return logits


    def call(self, inputs, training=False):

        encoder_token_ids, decoder_token_ids = inputs

        return self._run_decoder(
            encoder_token_ids,
            decoder_token_ids,
            training=training
        )


# ============================================================
# 4. Load the Original Baseline Model
# ============================================================

@st.cache_resource
def load_chatbot():

    for file_path in [
        WEIGHTS_PATH,
        VOCAB_PATH,
        CONFIG_PATH
    ]:

        if not file_path.is_file():
            raise FileNotFoundError(
                f"Model artifact not found: {file_path}"
            )

    # Load vocabulary
    with open(VOCAB_PATH, "r", encoding="utf-8") as file:

        token_to_id = json.load(file)

    id_to_token = {
        int(index): token
        for token, index in token_to_id.items()
    }

    # Load configuration
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:

        config = json.load(file)

    if len(token_to_id) != config["vocab_size"]:
        raise ValueError("Vocabulary size does not match model configuration.")

    special = config["special_tokens"]

    PAD_ID = special["pad"]
    SOS_ID = special["sos"]
    EOS_ID = special["eos"]

    # Rebuild the original architecture
    model = HybridSeq2Seq(
        vocab_size=config["vocab_size"],
        embedding_dim=config["embedding_dim"],
        encoder_units=config["encoder_units"],
        decoder_units=config["decoder_units"],
        pad_id=PAD_ID
    )

    # Build the model before loading weights
    dummy_encoder = np.full(
        (1, config["max_source_length"]),
        PAD_ID,
        dtype=np.int32
    )

    dummy_encoder[0, 0] = EOS_ID

    dummy_decoder = np.full(
        (1, config["decoder_steps"]),
        PAD_ID,
        dtype=np.int32
    )

    dummy_decoder[0, 0] = SOS_ID

    _ = model(
        (
            tf.constant(dummy_encoder),
            tf.constant(dummy_decoder)
        ),
        training=False
    )

    # Load the original baseline weights
    model.load_weights(str(WEIGHTS_PATH))

    # Initialize Hazm
    normalizer = Normalizer()
    tokenizer = WordTokenizer()

    return (
        model,
        token_to_id,
        id_to_token,
        config,
        normalizer,
        tokenizer
    )


# ============================================================
# 5. Persian Text Processing
# ============================================================

def detokenize_persian(tokens):

    text = " ".join(tokens)

    text = re.sub(
        r"\s+([،؛؟!,.:%])",
        r"\1",
        text
    )

    text = re.sub(
        r"([(\[«])\s+",
        r"\1",
        text
    )

    text = re.sub(
        r"\s+([)\]»])",
        r"\1",
        text
    )

    return text.strip()


# ============================================================
# 6. Autoregressive Response Generation
# ============================================================


# Response Generation - Baseline Model

def generate_reply(
    question,
    model,
    token_to_id,
    id_to_token,
    config,
    normalizer,
    tokenizer
):

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    special = config["special_tokens"]

    PAD_ID = special["pad"]
    UNK_ID = special["unk"]
    SOS_ID = special["sos"]
    EOS_ID = special["eos"]

    # Normalize and tokenize the user question
    normalized_question = normalizer.normalize(
        question.strip()
    )

    question_tokens = tokenizer.tokenize(
        normalized_question
    )

    if not question_tokens:
        raise ValueError("No valid tokens found.")

    # Calculate OOV rate
    unknown_count = sum(
        token not in token_to_id
        for token in question_tokens
    )

    oov_rate = unknown_count / len(question_tokens)

    # Check input length
    max_source_length = config["max_source_length"]

    was_truncated = (
        len(question_tokens) + 1 > max_source_length
    )

    # Convert tokens into IDs
    source_ids = [
        token_to_id.get(token, UNK_ID)
        for token in question_tokens
    ]

    source_ids.append(EOS_ID)

    # Preserve EOS during truncation
    if len(source_ids) > max_source_length:
        source_ids = (
            source_ids[:max_source_length - 1]
            + [EOS_ID]
        )

    # Apply right padding
    encoder_input = np.full(
        (1, max_source_length),
        PAD_ID,
        dtype=np.int32
    )

    encoder_input[0, :len(source_ids)] = source_ids

    # Encode the question
    encoder_outputs, decoder_state, encoder_mask = model.encode(
        tf.constant(encoder_input),
        training=False
    )

    # Start decoding with SOS
    current_token = tf.constant(
        [SOS_ID],
        dtype=tf.int32
    )

    generated_tokens = []

    # Punctuation tokens in the vocabulary
    punctuation_tokens = {
        ".", "،", "؛", "؟", "!", ","
    }

    punctuation_ids = {
        token_to_id[token]
        for token in punctuation_tokens
        if token in token_to_id
    }

    # Autoregressive greedy decoding
    for step in range(config["decoder_steps"]):

        logits, decoder_state, attention_weights = model.decode_step(
            current_token,
            decoder_state,
            encoder_outputs,
            encoder_mask,
            training=False
        )

        next_logits = tf.identity(logits[0])

        # Never generate padding or SOS
        blocked_ids = {PAD_ID, SOS_ID}

        # Avoid punctuation at the beginning of the answer
        # and prevent consecutive punctuation tokens
        if (
            not generated_tokens
            or generated_tokens[-1] in punctuation_tokens
        ):
            blocked_ids.update(punctuation_ids)

        blocked_ids = sorted(blocked_ids)

        if blocked_ids:

            indices = tf.constant(
                [[token_id] for token_id in blocked_ids],
                dtype=tf.int32
            )

            updates = tf.fill(
                [len(blocked_ids)],
                tf.cast(-1e9, next_logits.dtype)
            )

            next_logits = tf.tensor_scatter_nd_update(
                next_logits,
                indices,
                updates
            )

        # Select the most likely next token
        predicted_id = int(
            tf.argmax(
                next_logits,
                axis=-1
            ).numpy()
        )

        # Stop at EOS
        if predicted_id == EOS_ID:
            break

        predicted_token = id_to_token.get(
            predicted_id,
            "<unk>"
        )

        if predicted_id == UNK_ID:
            predicted_token = "واژه‌ناشناخته"

        generated_tokens.append(predicted_token)

        # Use the predicted token for the next step
        current_token = tf.constant(
            [predicted_id],
            dtype=tf.int32
        )

    # Convert generated tokens to readable Persian text
    answer = detokenize_persian(generated_tokens)

    if not answer:
        answer = "متأسفانه نتوانستم پاسخ مناسبی تولید کنم."

    return {
        "answer": answer,
        "oov_rate": oov_rate,
        "was_truncated": was_truncated
    }



# ============================================================
# 7. Streamlit User Interface
# ============================================================

st.markdown(
    """
    <style>
    .stApp {
        direction: rtl;
        text-align: right;
    }

    [data-testid="stChatMessage"] {
        direction: rtl;
        text-align: right;
    }

    [data-testid="stChatInput"] {
        direction: rtl;
    }
    </style>
    """,
    unsafe_allow_html=True
)


st.title("🤖 دستیار هوشمند هوش مصنوعی")

st.caption(
    "Persian Hybrid Neural Chatbot"
)

st.markdown(
    """
    به دستیار آموزشی هوش مصنوعی خوش آمدی!

    می‌توانی درباره موضوعات زیر سؤال بپرسی:

    - Artificial Intelligence
    - Machine Learning
    - Deep Learning
    - Neural Networks
    - RNN, LSTM and GRU
    - Encoder-Decoder
    - Attention Mechanism
    """
)


# Load trained model
try:

    (
        model,
        token_to_id,
        id_to_token,
        config,
        normalizer,
        tokenizer
    ) = load_chatbot()

except Exception as error:

    st.error(f"Model loading failed: {error}")
    st.stop()


# Sidebar
with st.sidebar:

    st.title("About the Project")

    st.markdown(
        """
        **Hybrid Neural Chatbot**

        Architecture:

        - Shared Embedding
        - Bidirectional LSTM Encoder
        - State Bridge
        - Bahdanau Attention
        - GRU Decoder
        - Dense Output Layer
        """
    )

    st.divider()

    st.caption(
        "Educational Deep Learning Project"
    )

    st.warning(
        "این مدل روی یک دیتاست کوچک آموزش دیده است "
        "و ممکن است پاسخ‌های ناقص یا نادرست تولید کند."
    )

    if st.button(
        "پاک کردن تاریخچه گفتگو",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.rerun()


# Initialize conversation history
if "messages" not in st.session_state:

    st.session_state.messages = []


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# Receive user input
prompt = st.chat_input(
    "سؤال خود را درباره هوش مصنوعی بپرس..."
)


if prompt:

    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        with st.spinner("در حال تولید پاسخ..."):

            try:

                result = generate_reply(
                    prompt,
                    model,
                    token_to_id,
                    id_to_token,
                    config,
                    normalizer,
                    tokenizer
                )

                answer = result["answer"]

                st.markdown(answer)

                if result["oov_rate"] > 0.15:

                    st.caption(
                        f"حدود {result['oov_rate']:.1%} "
                        "از کلمات سؤال در Vocabulary مدل وجود ندارند."
                    )

                if result["was_truncated"]:

                    st.warning(
                        "بخشی از سؤال به دلیل محدودیت طول ورودی پردازش نشد."
                    )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as error:

                st.error(
                    f"خطا در تولید پاسخ: {error}"
                )
