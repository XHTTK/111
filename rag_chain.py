from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage, AIMessage
from document_processor import DocumentProcessor
import os

class SimpleQA:
    def __init__(self):
        self.document_processor = DocumentProcessor()
        self.retriever = None
        self.chat_history = []
        self.llm = None
        self._init_llm()

    def _init_llm(self):
        zhipu_key = os.getenv("ZHIPU_API_KEY")
        groq_key = os.getenv("GROQ_API_KEY")
        deepseek_key = os.getenv("DEEPSEEK_API_KEY")
        openai_key = os.getenv("OPENAI_API_KEY")

        api_key = zhipu_key or groq_key or deepseek_key or openai_key
        provider = "Zhipu" if zhipu_key else ("Groq" if groq_key else ("DeepSeek" if deepseek_key else "OpenAI"))

        if api_key:
            try:
                from langchain_openai import ChatOpenAI

                if zhipu_key:
                    self.llm = ChatOpenAI(
                        model="glm-4.7-flash",
                        openai_api_key=api_key,
                        openai_api_base="https://open.bigmodel.cn/api/paas/v4/",
                        temperature=0.3,
                        max_tokens=2048
                    )
                    print(f"{provider} LLM (GLM-4.7-Flash) initialized successfully!")
                elif groq_key:
                    self.llm = ChatOpenAI(
                        model="mixtral-8x7b-32768",
                        openai_api_key=api_key,
                        openai_api_base="https://api.groq.com/openai/v1",
                        temperature=0.3,
                        max_tokens=2048
                    )
                    print(f"{provider} LLM (Mixtral) initialized successfully!")
                elif deepseek_key:
                    self.llm = ChatOpenAI(
                        model="deepseek-chat",
                        openai_api_key=api_key,
                        openai_api_base="https://api.deepseek.com/v1",
                        temperature=0.3,
                        max_tokens=4096
                    )
                    print(f"{provider} LLM (DeepSeek) initialized successfully!")
                else:
                    self.llm = ChatOpenAI(
                        model="gpt-3.5-turbo",
                        openai_api_key=api_key,
                        temperature=0.3,
                        max_tokens=2048
                    )
                    print(f"{provider} LLM (GPT-3.5) initialized successfully!")
            except Exception as e:
                print(f"Failed to initialize LLM: {e}")
                self.llm = None
        else:
            print("No API key found. Using template responses.")

    def init_chain(self):
        self.retriever = self.document_processor.get_retriever(k=6)
        return self.retriever

    def add_documents(self, file_paths):
        print(f"Adding documents: {file_paths}")
        try:
            documents = []
            for file_path in file_paths:
                docs = self.document_processor.load_document(file_path)
                docs = self.document_processor.split_documents(docs)
                documents.extend(docs)
            
            self.document_processor.add_documents(documents)
            result = len(documents)
            print(f"Documents processed: {result}")
            self.init_chain()
            return result
        except Exception as e:
            print(f"Error adding documents: {str(e)}")
            return 0

    def query(self, question):
        if self.retriever is None:
            self.init_chain()

        print(f"Querying: {question}")
        try:
            relevant_docs = self.retriever.invoke(question)
            context = "\n\n".join([doc.page_content for doc in relevant_docs])

            if self.llm is not None and context.strip():
                try:
                    chat_history_text = ""
                    if self.chat_history:
                        chat_history_text = "\n\n对话历史：\n" + "\n".join([f"用户：{q}\n助手：{a}" for q, a in self.chat_history[-3:]])

                    prompt = f"""你是一个专业的智能问答助手，擅长根据提供的文档内容准确回答用户问题。

## 任务要求
1. 仔细阅读以下参考文档，理解其中的关键信息
2. 结合对话历史（如有），更好地理解用户意图
3. 基于文档内容，用准确、清晰的语言回答用户问题
4. 如果文档中有明确答案，直接给出；如果需要推理，确保推理合理
5. 如果文档中确实没有相关信息，请明确说明

## 参考文档
---
{context}
---
{chat_history_text}

## 用户问题
{question}

## 回答要求
- 直接、简洁地回答问题
- 如有必要，可举例说明
- 保持专业、友好的语气
- 回答："""

                    answer = self.llm.invoke(prompt)
                    if hasattr(answer, 'content'):
                        answer_text = answer.content
                    else:
                        answer_text = str(answer)
                except Exception as e:
                    answer_text = f"抱歉，处理问题时出现错误：{str(e)}"
            elif not context.strip():
                answer_text = "📋 请先上传文档，然后再提问。这样我才能根据文档内容为您解答。"
            else:
                answer_text = f"📄 **基于文档内容的回答：**\n\n**问题：** {question}\n\n**参考文档：**\n{context[:800]}...\n\n---\n\n💡 **提示：** 要获得更精准的回答，请确保上传的文档内容与问题相关。"

            self.chat_history.append((question, answer_text))
            if len(self.chat_history) > 10:
                self.chat_history = self.chat_history[-10:]

            return {
                "answer": answer_text,
                "source_documents": [doc.page_content for doc in relevant_docs]
            }
        except Exception as e:
            print(f"Error querying: {str(e)}")
            return {"answer": f"查询出错：{str(e)}", "source_documents": []}

    def clear_memory(self):
        self.chat_history = []

    def get_memory(self):
        return {"chat_history": self.chat_history}

class RAGChain(SimpleQA):
    pass