
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

load_dotenv()


def main():

    # Initialize Ollama model
    llm = ChatOllama(
        model="gemma3:270m",
        temperature=0.7
    )

    # Create Prompt Template
    prompt_template = PromptTemplate(
        input_variables=["topic"],
        template="Explain {topic} in simple English with one real-world example."
    )

    # Take user input
    user_topic = input("Enter a topic: ")

    # Format the prompt
    formatted_prompt = prompt_template.format(
        topic=user_topic
    )

    # Get response from Ollama
    response = llm.invoke(formatted_prompt)

    print("\nAI Response:")
    print(response.content)


if __name__ == "__main__":
    main()
