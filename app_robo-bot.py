import streamlit as st
import pandas as pd
from groq import Groq
from dotenv import load_dotenv
import os

# Load API key
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Load dataset
df = pd.read_csv("robotics_chatbot_clean_1000_plus_dataset.csv")

# Detect category from dataset
def detect_category(user_input):
    user_input_lower = user_input.lower()
    for _, row in df.iterrows():
        if any(word in user_input_lower for word in row["Question"].lower().split()):
            return row["Category"]
    return "General"

# Get response from Groq
def is_relevant_topic(user_input):
    relevant_keywords = [
        # Robotics
        "robot", "robotics", "actuator", "sensor", "servo", "motor",
        "encoder", "gripper", "manipulator", "arm", "autonomous",
        "navigation", "slam", "ros", "kinematics", "end effector",
        # Electronics
        "circuit", "electronics", "resistor", "capacitor", "transistor",
        "diode", "led", "voltage", "current", "power", "arduino",
        "raspberry", "microcontroller", "breadboard", "oscilloscope",
        "multimeter", "pcb", "soldering", "relay", "transformer",
        # Physics
        "physics", "force", "motion", "velocity", "acceleration",
        "friction", "gravity", "energy", "torque", "momentum",
        "electromagnetic", "magnetic", "optics", "thermodynamics",
        "mechanics", "newton", "electricity", "magnetism",
        # Programming & AI
        "programming", "python", "code", "algorithm", "machine learning",
        "artificial intelligence", "ai", "control system", "pid",
        "embedded", "firmware", "hardware", "software",
        # General Tech
        "battery", "wire", "connection", "component", "module",
        "signal", "frequency", "wireless", "bluetooth", "wifi",
        "lidar", "camera", "ultrasonic", "infrared", "imu"
    ]
    user_input_lower = user_input.lower()
    return any(keyword in user_input_lower for keyword in relevant_keywords)

def get_response(user_input):
    try:
        # Check if topic is relevant
        if not is_relevant_topic(user_input):
            return """❌ Sorry! I can only answer questions related to:
            \n✅ Robotics
            \n✅ Electronics
            \n✅ Physics
            \n✅ Related Engineering Fields
            \nPlease ask a question related to these topics!"""

        category = detect_category(user_input)

        if category == "Definition":
            prompt = f"""You are a robotics expert teacher.
            Explain this robotics concept in very simple terms
            for a beginner student: {user_input}
            Keep it short, clear and easy to understand."""

        elif category == "Project_Idea":
            prompt = f"""You are a robotics project mentor.
            The student has these components: {user_input}
            Suggest 3 simple robotics project ideas they can build.
            Include difficulty level and estimated cost in INR."""

        else:
            prompt = f"""You are a robotics hardware expert.
            Help troubleshoot this robotics hardware problem: {user_input}
            Give step by step solution in simple terms."""

        chat_completion = client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            model="llama-3.3-70b-versatile",
        )
        return chat_completion.choices[0].message.content

    except Exception as e:
        return f"⚠️ Error: {str(e)}"

# Streamlit UI
st.set_page_config(page_title="Robotics Chatbot", page_icon="🤖")
st.title("🤖 Robotics Domain Chatbot")
st.write("Ask me about robotics definitions, project ideas, or troubleshooting!")

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
if prompt := st.chat_input("Ask your robotics question here..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = get_response(prompt)
            st.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})
