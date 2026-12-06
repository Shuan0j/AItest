import ollama
from pathlib import Path
from math import sqrt


def load_document(folder: Path):
    documents = []
    for path in folder.glob("*.md"):
        with open(path, "r", encoding="utf-8") as f:
            documents.append({
            "source": path.name,
            "text": f.read(),
    })
    return documents

def cosine_similarity(a, b):
    dot_product = sum(x * y for x, y in zip(a, b))
    length_a = sqrt(sum(x * x for x in a))
    length_b = sqrt(sum(y * y for y in b))

    if length_a == 0 or length_b == 0:
        return 0.0

    return dot_product / (length_a * length_b) 

def main():
        question = input("請輸入問題：").strip()

        documents = load_document(Path("docs"))
        if not documents:
            raise SystemExit("找不到可供查詢的 Markdown 文件。")

        question_vector = ollama.embed(
            model="embeddinggemma:latest",
            input=question,
        ).embeddings[0]

        results = []
        
        for document in documents:
            document_vector = ollama.embed(
                model="embeddinggemma:latest",
                input=document["text"],
            ).embeddings[0]
            score = cosine_similarity(question_vector, document_vector)
            results.append({"score": score, "document": document})

        results.sort(key=lambda result: result["score"], reverse=True)

        context_parts = []
        for result in results[:2]:
            document = result["document"]
            source = document["source"]
            score = result["score"]
            print(f"{score:.3f}  {source}")
            context_parts.append(f"[{source}]\n{document['text']}")
        context = "\n\n".join(context_parts)

        response = ollama.chat(
            model="qwen2.5:1.5b",
            options={"temperature": 0},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "請用繁體中文回答。先確認文件中的規則適用於問題所指的設備或事項。\n"
                        "只有文件明確涵蓋該設備或事項時，才能引用規則。禁止把相似設備的規則類推過去。\n"
                        "例如，文件只講咖啡機漏水，問題卻問飲水機漏水，"
                        "正確回答只有：文件沒有提供這項資訊。\n"
                        "如果文件完全沒有答案，只輸出上述句子。\n"
                        "有答案時，只列出文件明示的做法，優先摘錄原句。"
                        "文件寫了「先」做什麼，就把該動作放在第一步。"
                        "禁止自行加上前置檢查、條件分支或後續處理。"
                        "每項做法後附上對應的來源檔名，格式為 [檔名]。\n"
                        "有答案時，照這個格式：請在使用後關燈。[example.md]\n"
                        "example.md 只是格式範例，請改用實際支持答案的檔名。\n"
                        "如果只有部分問題有答案，回答有依據的部分，並指出其餘部分查不到。"
                    ),
                },
                {
                    "role": "user",
                    "content": f"文件：\n{context}\n\n問題：{question}",
                },
            ],
        )

        print("\n答案：")
        print(response.message.content)

if __name__ == "__main__":
    main()
