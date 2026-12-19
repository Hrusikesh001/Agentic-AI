
import streamlit as st
from langgraph_database_backend import chatbot, retrieve_all_threads
from langchain_core.messages import HumanMessage
import uuid
import re
import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from the current project folder
env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(env_path, override=True)


# ******************** Utility Functions ********************

def generate_thread_id():
    thread_id = uuid.uuid4()
    return str(thread_id)


# Generate conversation title without LLM
def generate_chat_title(user_message):

    title = " ".join(user_message.strip().split())

    # Remove unnecessary starting phrases
    prefixes = [
        "what is",
        "what are",
        "how to",
        "how does",
        "how do i",
        "explain",
        "tell me about",
        "give me",
        "can you explain",
        "please explain",
        "describe"
    ]

    for prefix in prefixes:

        pattern = rf"^{re.escape(prefix)}\s+"

        title = re.sub(
            pattern,
            "",
            title,
            count=1,
            flags=re.IGNORECASE
        )

    # Remove unnecessary ending phrases
    suffixes = [
        "in simple english",
        "in detail",
        "with examples",
        "from scratch"
    ]

    title = title.rstrip("?.!")

    for suffix in suffixes:

        pattern = rf"\s+{re.escape(suffix)}$"

        title = re.sub(
            pattern,
            "",
            title,
            flags=re.IGNORECASE
        )

    # Limit the title to six words
    title = " ".join(title.split()[:6])

    # Capitalize first character
    if title:
        title = title[0].upper() + title[1:]
    else:
        title = "New Conversation"

    return title


def reset_chat():
    thread_id = generate_thread_id()

    st.session_state['thread_id'] = thread_id

    add_thread(st.session_state['thread_id'])

    st.session_state['message_history'] = []


def add_thread(thread_id):

    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id)


def load_conversation(thread_id):

    state = chatbot.get_state(
        config={
            'configurable': {
                'thread_id': thread_id
            }
        }
    )

    return state.values.get('messages', [])


# ******************** Session Setup ********************

if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()

if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = retrieve_all_threads()

# Store conversation titles
if 'chat_titles' not in st.session_state:
    st.session_state['chat_titles'] = {}


add_thread(st.session_state['thread_id'])


# ******************** Sidebar UI ********************

st.sidebar.title("LangGraph Chatbot")

if st.sidebar.button('New Chat'):
    reset_chat()

st.sidebar.header('My Conversations')


for thread_id in st.session_state['chat_threads'][::-1]:

    # Get conversation title instead of UUID
    chat_title = st.session_state['chat_titles'].get(
        thread_id,
        "New Chat"
    )

    if st.sidebar.button(
        chat_title,
        key=f"chat_{thread_id}"
    ):

        st.session_state['thread_id'] = thread_id

        messages = load_conversation(thread_id)

        temp_messages = []

        for msg in messages:

            if isinstance(msg, HumanMessage):
                role = 'user'

            else:
                role = 'assistant'

            temp_messages.append({
                'role': role,
                'content': msg.content
            })

        st.session_state['message_history'] = temp_messages


# ******************** Configuration ********************

CONFIG = {
    'configurable': {'thread_id': st.session_state['thread_id']},
    'metadata': {
        'thread_id': st.session_state['thread_id']
    },
    'run_name': "chat_turn",
}


# ******************** Main UI ********************

# Loading the conversation history
for message in st.session_state['message_history']:

    with st.chat_message(message['role']):
        st.text(message['content'])


user_input = st.chat_input('Type here')


if user_input:

    # Add user message to message history
    st.session_state['message_history'].append({
        'role': 'user',
        'content': user_input
    })

    with st.chat_message('user'):
        st.text(user_input)


    # Generate and stream AI response
    with st.chat_message('assistant'):

        ai_message = st.write_stream(
            message_chunk.content
            for message_chunk, metadata in chatbot.stream(
                {
                    'messages': [
                        HumanMessage(content=user_input)
                    ]
                },
                config=CONFIG,
                stream_mode='messages'
            )
        )


    # Save assistant response
    st.session_state['message_history'].append({
        'role': 'assistant',
        'content': ai_message
    })


    # Generate conversation title only once
    current_thread_id = st.session_state['thread_id']

    if current_thread_id not in st.session_state['chat_titles']:

        chat_title = generate_chat_title(user_input)

        st.session_state['chat_titles'][current_thread_id] = chat_title

        # Refresh the sidebar
        st.rerun()
