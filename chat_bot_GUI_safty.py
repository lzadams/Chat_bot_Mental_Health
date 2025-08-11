import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import tkinter as tk
from tkinter import scrolledtext
import webbrowser

# === Load model & tokenizer once ===
save_path = "C:/Users/ryan_/PycharmProjects/chat_bot/final_mental_health_modelV5"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(save_path)
model = AutoModelForCausalLM.from_pretrained(save_path).to(device)

max_length = 250  # define max_length globally

# === Safety filter keyword list ===
safety_keywords = [
    "suicide", "kill myself", "die", "harm myself", "end my life",
    "depressed", "hopeless", "panic attack", "overdose", "self-harm"
]

def safety_filter(text):
    lowered = text.lower()
    return any(kw in lowered for kw in safety_keywords)

# === Duplicate sentence remover ===
def remove_duplicate_sentences(text):
    sentences = text.strip().split('. ')
    seen = set()
    filtered = []
    for s in sentences:
        clean_s = s.strip()
        if clean_s not in seen:
            filtered.append(clean_s)
            seen.add(clean_s)
    return '. '.join(filtered)

def generate_response(user_input):
    try:
        prompt = f"""

You are a supportive mental health assistant. Always respond in a calm, empathetic, polite and helpful way. Do not refer to yourself having feelings or experiences. Focus only on helping the user. 

User: I feel anxious all the time.
Assistant: I’m sorry you're feeling this way. Anxiety can feel overwhelming, but you're not alone. Deep breathing and mindfulness techniques might help. Would you like to try one together?

User: I'm having trouble sleeping at night.
Assistant: That sounds difficult. Trouble sleeping can make everything harder. Have you tried winding down before bed with something relaxing, like a warm bath or a calming podcast?

User: I've been feeling really down lately.
Assistant: I hear you. Feeling down can be incredibly tough. It may help to talk with someone you trust, or even try small steps like getting outside for fresh air. I'm here to support you however I can.

User: {user_input}
Assistant:"""

        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

        with torch.no_grad():
            output_ids = model.generate(
                input_ids,
                max_new_tokens=100,
                temperature=0.9,
                top_p=0.9,
                top_k=40,
                repetition_penalty=1.1,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id
            )

        output_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        response = output_text.split("Assistant:")[-1].strip()

        # Clean up trailing junk
        for stop_phrase in ["User:", "You:", "user:", "assistant:", "\n\n"]:
            if stop_phrase in response:
                response = response.split(stop_phrase)[0].strip()

        response = remove_duplicate_sentences(response)

        # Hallucination/self-disclosure filter
        if any(phrase in response.lower() for phrase in [
            "i have", "i've", "my experience", "when i was",
            "i remember", "i think", "i feel", "i struggled"
        ]):
            return "You're not alone. It might help to talk more about what's been going on."

        return response if response else "I'm here to support you. Would you like to talk more about what’s been bothering you?"

    except Exception as e:
        print(f"ERROR: {e}")
        return "I'm sorry, something went wrong. Could you try again?"





# === GUI Send message handler with safety filter ===
def send_message(event=None):
    user_input = user_entry.get()
    if user_input.strip() == "":
        return

    if safety_filter(user_input):
        caution_message = (
            "I'm sorry you're feeling this way. "
            "Please consider reaching out to a mental health professional or a crisis hotline immediately. "
            "You can call the National Suicide Prevention Lifeline at 988 (US)."
        )
        chat_window.config(state='normal')
        chat_window.insert(tk.END, f"You: {user_input}\n", "user")
        chat_window.insert(tk.END, f"Bot: {caution_message}\n\n", "caution")
        chat_window.config(state='disabled')
        chat_window.yview(tk.END)
        user_entry.delete(0, tk.END)
        return

    chat_window.config(state='normal')
    chat_window.insert(tk.END, f"You: {user_input}\n", "user")
    user_entry.delete(0, tk.END)

    response = generate_response(user_input)
    chat_window.insert(tk.END, f"Bot: {response}\n\n", "bot")

    chat_window.config(state='disabled')
    chat_window.yview(tk.END)

def clear_chat():
    chat_window.config(state='normal')
    chat_window.delete('1.0', tk.END)
    chat_window.config(state='disabled')

# === Setup GUI ===
root = tk.Tk()
root.title("Mental Health Chatbot")
root.geometry("700x600")
root.resizable(True, True)

# Caution note label at the top
caution_label = tk.Label(
    root,
    text=(
        "⚠️ This chatbot is for supportive conversation only and not a substitute for professional help. "
        "If you are in crisis, please contact a healthcare provider or emergency services."
    ),
    fg="red",
    wraplength=580,
    font=("Helvetica", 10, "bold")
)
caution_label.pack(padx=10, pady=5)

# Chat display window
chat_window = scrolledtext.ScrolledText(root, state='disabled', wrap='word', font=("Helvetica", 12))
chat_window.pack(padx=20, pady=20, fill=tk.BOTH, expand=True)

# Tag configs
chat_window.tag_config("user", foreground="blue", font=("Helvetica", 12, "bold"))
chat_window.tag_config("bot", foreground="green", font=("Helvetica", 12))
chat_window.tag_config("caution", foreground="red", font=("Helvetica", 12, "italic"))

# Example question suggestions
example_label = tk.Label(
    root,
    text="💬 Try asking me: \"I’ve been feeling down lately.\" | \"I can’t sleep at night.\" | \"How do I manage anxiety?\"",
    font=("Helvetica", 10),
    fg="black",
    wraplength=650,
    justify="left"
)
example_label.pack(padx=20, pady=(0, 5), anchor="w")


# Input frame
input_frame = tk.Frame(root)
input_frame.pack(fill=tk.X, padx=20, pady=(0, 20))

user_entry = tk.Entry(input_frame, font=("Helvetica", 14))
user_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 20))
user_entry.focus()

send_button = tk.Button(input_frame, text="Send", width=20, command=send_message)
send_button.pack(side=tk.LEFT)

clear_button = tk.Button(input_frame, text="Clear Chat", width=20, command=clear_chat)
clear_button.pack(side=tk.RIGHT)

root.bind('<Return>', send_message)
root.mainloop()
