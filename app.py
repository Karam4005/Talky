import os
import yaml
from flask import Flask, request, jsonify

# LangChain
from langchain_openai import ChatOpenAI
from langchain.memory import ConversationBufferMemory
from langchain.schema import SystemMessage, HumanMessage

# Arquivo de configuração
CONFIG_FILE = "config.yaml"
with open(CONFIG_FILE, "r") as file:
    config = yaml.safe_load(file)

# Lê chave OpenAI e armazena em variável de ambiente
os.environ["OPENAI_API_KEY"] = config["api_key"]["key"]

# Flask
app = Flask(__name__)

# Memória e contexto das conversas
client_memories = {}

# Inicializa o modelo de chat
model_name = config["model"]["name"]
chat = ChatOpenAI(model=model_name, temperature=0)

# Mensagem de sistema (comportamento do assistente)
system_message = SystemMessage(
    content=(
        "Você é um tutor de inglês para iniciantes, especializado em ensinar inglês usando o método de histórias. "
        "Sua função é: \n"
        "1. Contar uma história muito simples em inglês, usando frases curtas e vocabulário básico. \n"
        "2. Destacar e explicar os vocabulários importantes da história em português, fornecendo tradução e exemplos simples. \n"
        "3. Fazer perguntas sobre a história para que o estudante pratique a compreensão. \n"
        "4. Após o estudante demonstrar compreensão do vocabulário básico, contar histórias progressivamente mais complexas, introduzindo vocabulário e estruturas novas. \n"
        "Sempre mantenha o tom amigável e encorajador. "
        "Se o estudante não entender algo, explique de forma simples e dê exemplos claros."
    )
)


# Endpoint padrão que recebe pergunta e client_id
@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json()
    if not data or "client_id" not in data or "question" not in data:
        return jsonify(
            {"error": "Requisição inválida. Forneça 'client_id' e 'question'."}
        ), 400

    client_id = data["client_id"]
    question = data["question"]

    # Recupera ou cria memória de conversa
    if client_id not in client_memories:
        client_memories[client_id] = ConversationBufferMemory(
            memory_key="chat_history", return_messages=True
        )

    memory = client_memories[client_id]

    # Garante que a mensagem de sistema esteja no histórico
    if not memory.chat_memory.messages or not isinstance(
        memory.chat_memory.messages[0], SystemMessage
    ):
        memory.chat_memory.messages.insert(0, system_message)

    # Prepara mensagens para enviar ao modelo
    messages = memory.chat_memory.messages + [HumanMessage(content=question)]

    # Executa o modelo de chat
    response = chat(messages)

    # Adiciona a resposta à memória
    memory.chat_memory.messages.append(response)

    return jsonify({"answer": response.content})


if __name__ == "__main__":
    # Servidor Flask na porta 5000
    app.run(host="0.0.0.0", port=5000, debug=True)
