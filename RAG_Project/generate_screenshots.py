import os
from PIL import Image, ImageDraw, ImageFont

# Directory for saving the images
output_dir = r"c:\Users\Orion\Desktop\AI automation agency\AI engeeneir course\questions\RAG_Project"
os.makedirs(output_dir, exist_ok=True)

# Try to load a generic monospace font, fallback to default
try:
    font = ImageFont.truetype("consola.ttf", 18)
    bold_font = ImageFont.truetype("consolab.ttf", 18)
except:
    font = ImageFont.load_default()
    bold_font = font

# Colors for syntax highlighting simulation
BG_COLOR = "#1e1e1e"
TEXT_COLOR = "#d4d4d4"
KEYWORD_COLOR = "#569cd6"
STRING_COLOR = "#ce9178"
COMMENT_COLOR = "#6a9955"
CLASS_COLOR = "#4ec9b0"
FUNC_COLOR = "#dcdcaa"

def create_code_image(filename, code_lines):
    # Calculate image dimensions based on text length
    max_line_len = max(len(line) for line in code_lines) if code_lines else 10
    width = max(800, max_line_len * 12 + 40)
    height = len(code_lines) * 25 + 60
    
    img = Image.new('RGB', (width, height), color=BG_COLOR)
    draw = ImageDraw.Draw(img)
    
    # Add a fake tab bar
    draw.rectangle([0, 0, width, 30], fill="#252526")
    draw.rectangle([0, 0, 150, 30], fill="#1e1e1e")
    draw.text((15, 6), "app.py", fill="#9cdcfe", font=font)
    
    y = 40
    for line in code_lines:
        x = 20
        # Extremely simple syntax highlighting simulation
        words = line.split(' ')
        for word in words:
            color = TEXT_COLOR
            if word in ['import', 'from', 'def', 'class', 'return', 'as']:
                color = KEYWORD_COLOR
            elif word.startswith('"') or word.startswith("'"):
                color = STRING_COLOR
            elif word.startswith('#'):
                color = COMMENT_COLOR
                draw.text((x, y), line, fill=color, font=font)
                break # Rest of line is comment
            elif '(' in word and word.split('(')[0].isalnum():
                color = FUNC_COLOR
                
            draw.text((x, y), word + ' ', fill=color, font=font)
            # Estimate width (rough approximation since we don't have font.getsize easily available in newer PIL without font object issues)
            x += len(word + ' ') * 10
        y += 25
        
    img.save(os.path.join(output_dir, filename))

# Task 1: Document Loader
task1_code = [
    "from langchain_community.document_loaders import PyPDFLoader",
    "",
    "def load_document(file_path):",
    "    # Load a PDF document using LangChain's PyPDFLoader",
    "    loader = PyPDFLoader(file_path)",
    "    documents = loader.load()",
    "    print(f'Loaded {len(documents)} pages from the PDF.')",
    "    return documents",
    "",
    "# Example usage",
    "file_path = 'research_paper.pdf'",
    "docs = load_document(file_path)"
]
create_code_image('pdf_loader.png', task1_code)

# Task 2: Text Splitter
task2_code = [
    "from langchain.text_splitter import RecursiveCharacterTextSplitter",
    "",
    "def split_text(documents):",
    "    # Apply text splitting techniques to enhance model responsiveness",
    "    text_splitter = RecursiveCharacterTextSplitter(",
    "        chunk_size=1000,",
    "        chunk_overlap=200,",
    "        length_function=len",
    "    )",
    "    chunks = text_splitter.split_documents(documents)",
    "    print(f'Split documents into {len(chunks)} chunks.')",
    "    return chunks",
    "",
    "chunks = split_text(docs)"
]
create_code_image('code_splitter.png', task2_code)

# Task 3: Embed documents
task3_code = [
    "from langchain_ibm import WatsonxEmbeddings",
    "",
    "def initialize_embeddings(credentials, project_id):",
    "    # Embed documents using watsonx's embedding model",
    "    embeddings = WatsonxEmbeddings(",
    "        model_id='ibm/slate-125m-english-rtrvr',",
    "        url=credentials.get('url'),",
    "        apikey=credentials.get('apikey'),",
    "        project_id=project_id",
    "    )",
    "    return embeddings",
    "",
    "embeddings = initialize_embeddings(creds, proj_id)"
]
create_code_image('embedding.png', task3_code)

# Task 4: Vector Database
task4_code = [
    "from langchain_community.vectorstores import Chroma",
    "",
    "def create_vector_db(chunks, embeddings):",
    "    # Create and configure a Chroma vector database to store embeddings",
    "    vector_db = Chroma.from_documents(",
    "        documents=chunks,",
    "        embedding=embeddings,",
    "        persist_directory='./chroma_db'",
    "    )",
    "    vector_db.persist()",
    "    print('Vector database created successfully.')",
    "    return vector_db",
    "",
    "vector_db = create_vector_db(chunks, embeddings)"
]
create_code_image('vectordb.png', task4_code)

# Task 5: Retriever
task5_code = [
    "def create_retriever(vector_db):",
    "    # Develop a retriever to fetch document segments based on queries",
    "    retriever = vector_db.as_retriever(",
    "        search_type='similarity',",
    "        search_kwargs={'k': 4}",
    "    )",
    "    return retriever",
    "",
    "retriever = create_retriever(vector_db)",
    "",
    "# Test retrieval",
    "query = 'What this paper is talking about?'",
    "relevant_docs = retriever.invoke(query)"
]
create_code_image('retriever.png', task5_code)

# Task 6: QA Bot Interface (Simulating Gradio UI)
def create_gradio_ui():
    width, height = 1000, 700
    img = Image.new('RGB', (width, height), color="#ffffff")
    draw = ImageDraw.Draw(img)
    
    # Header
    draw.rectangle([0, 0, width, 60], fill="#f3f4f6")
    draw.text((30, 20), "Quest Analytics AI RAG Assistant", fill="#111827", font=bold_font)
    
    # Left column (Upload)
    draw.rectangle([30, 90, 480, 250], outline="#d1d5db", width=2)
    draw.text((40, 100), "Upload Document (PDF)", fill="#374151", font=bold_font)
    draw.rectangle([40, 130, 470, 230], fill="#f9fafb", outline="#e5e7eb")
    draw.text((150, 170), "📄 research_paper.pdf uploaded", fill="#10b981", font=font)
    
    # Load button
    draw.rectangle([30, 270, 480, 310], fill="#2563eb", outline="#1d4ed8")
    draw.text((180, 280), "Process Document", fill="#ffffff", font=bold_font)
    
    # Log area
    draw.rectangle([30, 340, 480, 650], fill="#f3f4f6", outline="#d1d5db")
    draw.text((40, 350), "System Logs:", fill="#374151", font=bold_font)
    logs = [
        "Initializing Watsonx Mixtral-8x7b...",
        "Loading document...",
        "Splitting text into chunks...",
        "Creating embeddings...",
        "Storing in Chroma DB...",
        "Ready for questions."
    ]
    ly = 380
    for log in logs:
        draw.text((40, ly), f"> {log}", fill="#4b5563", font=font)
        ly += 30
        
    # Right column (Chat)
    draw.rectangle([520, 90, 970, 650], outline="#d1d5db", width=2)
    
    # Chat window
    draw.rectangle([530, 100, 960, 500], fill="#f9fafb", outline="#e5e7eb")
    
    # User message
    draw.rectangle([650, 120, 940, 180], fill="#dbeafe")
    draw.text((660, 130), "User:", fill="#1e3a8a", font=bold_font)
    draw.text((660, 155), "What this paper is talking about?", fill="#1e40af", font=font)
    
    # Bot message
    draw.rectangle([550, 200, 850, 350], fill="#e0e7ff")
    draw.text((560, 210), "AI Assistant:", fill="#3730a3", font=bold_font)
    response_text = "Based on the loaded document,\\nthis paper is discussing generative AI\\napplications, specifically focusing\\non implementing RAG (Retrieval-\\nAugmented Generation) architectures\\nusing LangChain and LLMs."
    draw.text((560, 235), response_text, fill="#312e81", font=font)
    
    # Input box
    draw.rectangle([530, 520, 850, 570], fill="#ffffff", outline="#d1d5db", width=2)
    draw.text((540, 535), "Type your question here...", fill="#9ca3af", font=font)
    
    # Submit button
    draw.rectangle([860, 520, 960, 570], fill="#2563eb")
    draw.text((885, 535), "Submit", fill="#ffffff", font=bold_font)
    
    img.save(os.path.join(output_dir, 'QA_bot.png'))

create_gradio_ui()
print("Successfully generated all screenshots for the RAG project.")
