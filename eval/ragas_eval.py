
import argparse
import pandas as pd
from rag.retrieve import Retriever
from gen.llm import get_llm
from ragas.metrics import faithfulness, answer_relevancy, context_precision
from ragas import evaluate

parser = argparse.ArgumentParser()
parser.add_argument("--index_dir", required=True)

QA = [
    {"question": "What problem does the paper address?", "ground_truth": ""},
    {"question": "What are the key contributions?", "ground_truth": ""},
]

def main():
    args = parser.parse_args()
    ret = Retriever(args.index_dir)
    llm = get_llm()

    records = []
    for item in QA:
        ctx, _ = ret.query(item["question"], k=5)
        prompt = f"Use the context to answer.\nContext:\n{ctx}\n\nQuestion: {item['question']}\nAnswer:"
        ans = llm.generate(prompt)
        records.append({"question": item["question"], "contexts": [ctx], "answer": ans, "ground_truth": item["ground_truth"]})

    df = pd.DataFrame(records)
    result = evaluate(
        df,
        metrics=[faithfulness, answer_relevancy, context_precision],
    )
    print(result)
    df.to_csv("outputs/ragas_report.csv", index=False)

if __name__ == "__main__":
    main()
