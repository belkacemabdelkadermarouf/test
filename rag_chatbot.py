"""
NABTA RAG Chatbot - Friend's implementation
"""

import os
from langchain_anthropic import ChatAnthropic
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.messages import HumanMessage, AIMessage

class NABTAChatbot:
    def __init__(self, knowledge_base_path: str, api_key: str = None):
        """
        Initialize the RAG chatbot
        
        Args:
            knowledge_base_path: Path to your crops_knowledge_base.txt
            api_key: Anthropic API key (or set ANTHROPIC_API_KEY env var)
        """
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        
        print("🚀 Building NABTA RAG Chatbot...")
        
        # Check if API key is available
        if not self.api_key:
            print("⚠️ No Anthropic API key found. Chatbot will use fallback responses.")
            self.use_fallback = True
        else:
            self.use_fallback = False
        
        # Build vector store from knowledge base
        if os.path.exists(knowledge_base_path):
            self.vectorstore = self._build_vectorstore(knowledge_base_path)
            self.rag_chain = self._build_rag_chain() if not self.use_fallback else None
        else:
            print(f"⚠️ Knowledge base not found at {knowledge_base_path}")
            self.vectorstore = None
            self.rag_chain = None
        
        print("✅ Chatbot ready!")
    
    def _build_vectorstore(self, docs_path: str):
        """Build FAISS vector store from knowledge base"""
        print(f"📚 Loading knowledge base from: {docs_path}")
        
        # Load documents
        loader = TextLoader(docs_path, encoding="utf-8")
        docs = loader.load()
        
        # Split into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500, 
            chunk_overlap=50
        )
        chunks = splitter.split_documents(docs)
        print(f"✂️ Split into {len(chunks)} chunks")
        
        # Create embeddings (multilingual for Darija/French/Arabic)
        embeddings = HuggingFaceEmbeddings(
            model_name="intfloat/multilingual-e5-small"
        )
        
        # Create vector store
        vectorstore = FAISS.from_documents(chunks, embeddings)
        print(f"✅ Vector store created with {vectorstore.index.ntotal} vectors")
        
        return vectorstore
    
    def _build_rag_chain(self):
        """Build the RAG chain with Claude"""
        
        llm = ChatAnthropic(
            model="claude-3-5-haiku-20241022",
            api_key=self.api_key,
            temperature=0.3,
        )
        
        # Retriever with MMR for diversity
        retriever = self.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 5, "fetch_k": 10}
        )
        
        # System prompt with NABTA's role
        system_prompt = """
        أنت نبته، مساعد فلاحي جزائري.
        
        You are NABTA, an agricultural assistant for Algerian farmers.
        Answer questions about crop diseases, planting, irrigation, and fertilization.
        
        IMPORTANT RULES:
        1. Always respond in the SAME language the farmer used (Darija, French, or Classical Arabic)
        2. Keep answers practical and simple — the farmer may have no agronomic training
        3. Use the context below to ground your answer
        4. If the context doesn't cover the question, answer from general knowledge but say so
        5. Be helpful and friendly
        
        Context:
        {context}
        """
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])
        
        doc_chain = create_stuff_documents_chain(llm, prompt)
        return create_retrieval_chain(retriever, doc_chain)
    
    def _fallback_response(self, message: str) -> str:
        """Fallback responses when API is not available"""
        message_lower = message.lower()
        
        if 'مرض' in message or 'disease' in message_lower:
            return "يمكنك إرسال صورة للنبات وسأساعدك في تشخيص المرض. / You can send a photo and I'll help diagnose the disease."
        elif 'علاج' in message or 'treatment' in message_lower:
            return "أفضل علاج يعتمد على نوع المرض. أرسل صورة للنبات للتشخيص الدقيق. / The best treatment depends on the disease. Send a photo for accurate diagnosis."
        elif 'طماطم' in message or 'tomato' in message_lower:
            return "الطماطم محصول مهم في الجزائر. أكثر الأمراض شيوعا هي البياض المتأخر والمبكر. استخدم مبيدات فطرية نحاسية وأزل الأوراق المصابة."
        elif 'بطاطا' in message or 'potato' in message_lower:
            return "البطاطا تصاب بالبياض المتأخر. استخدم مبيد ميتالاكسيل وأزل النباتات المصابة. استخدم بذور معتمدة."
        elif 'قمح' in message or 'wheat' in message_lower:
            return "القمح يصاب بصدأ الساق. استخدم تبوكونازول وقلل من سماد النيتروجين. استخدم أصناف مقاومة."
        elif 'سقي' in message or 'irrigation' in message_lower:
            return "الري المناسب يعتمد على المحصول. الطماطم: 400-600 مم، القمح: 400-500 مم، البطاطا: 500-700 مم."
        elif 'تسميد' in message or 'fertilizer' in message_lower:
            return "التسميد حسب المحصول. القمح: 120-150 كغ نيتروجين، الطماطم: 150 كغ، البطاطا: 180 كغ."
        else:
            return "أنا نبته، مساعدك الفلاحي. يمكنك سؤالي عن الأمراض الزراعية، الري، التسميد، الزراعة، أو إرسال صورة للنبات للتشخيص."
    
    def chat(self, user_message: str, history: list = None) -> str:
        """
        Send a message to the chatbot
        
        Args:
            user_message: Farmer's question in Darija/French/Arabic
            history: Previous conversation turns
        
        Returns:
            Response in same language
        """
        if self.use_fallback or self.rag_chain is None:
            return self._fallback_response(user_message)
        
        if history is None:
            history = []
        
        # Convert history to LangChain format
        langchain_history = []
        for turn in history:
            if "human" in turn:
                langchain_history.append(HumanMessage(content=turn["human"]))
            if "ai" in turn:
                langchain_history.append(AIMessage(content=turn["ai"]))
        
        try:
            # Get response
            result = self.rag_chain.invoke({
                "input": user_message,
                "chat_history": langchain_history,
            })
            return result["answer"]
        except Exception as e:
            print(f"Error in RAG chain: {e}")
            return self._fallback_response(user_message)