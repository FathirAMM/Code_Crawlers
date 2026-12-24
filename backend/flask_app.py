from flask import Flask, jsonify, render_template, request
from finetuning import fine_tune_model
from rag_application import answer_question, get_urls
from flask_cors import CORS
from chat_with_pdf import answer_pdf, answer_only
from inject_vector import inject_to_faiss, inject_to_pinecone
import tempfile
import os
import config
from feed_back import save_feedback_to_csv, save_report_to_csv
from own_model import answer_question_own_model
from inject_csv_url import inject_url, inject_csv
from report_gen import report_generation
from evaluation import evaluate_rag_using_ragas
from helpers import ALLOWED_UPLOADS, clamp_report_count, file_extension, mask_key, safe_filename

app = Flask(__name__)
CORS(app)


@app.route("/api/hello", methods=["GET"])
def hello():
    return jsonify({"message": "Hello, World!"})


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/api/answer_question", methods=["POST"])
def api_answer_question():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    model = data.get("model")
    database_name = data.get("database")
    api_key = data.get("apikey")
    print({"question": question, "model": model, "database": database_name, "apikey": mask_key(api_key)})
    if not question or not model or not database_name:
        return jsonify({"error": "question, model and database are required"}), 400
    urls = []
    options = ["gpt-4", "gpt-3.5-turbo", "mistral", "llama2-7b", "gemma-7b", "claude-2"]
    if model in options:
        try:
            result, relevant_images = answer_question(question, model, database_name)

            try:
                urls = get_urls(question)
            except Exception as e:
                print({"error": str(e)})

            return jsonify(
                {"result": result, "relevant_images": relevant_images, "urls": urls}
            )
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        except Exception as e:
            print({"error": str(e)})
            return jsonify({"error": str(e)}), 500

    else:
        try:
            result, relevant_images = answer_question_own_model(
                question, model, database_name, api_key
            )
            try:
                urls = get_urls(question)
            except Exception as e:
                print({"error": str(e)})
            return jsonify(
                {"result": result, "relevant_images": relevant_images, "urls": urls}
            )
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        except Exception as e:
            print({"error": str(e)})
            return jsonify({"error": str(e)}), 500


@app.route("/api/finetune", methods=["POST"])
def finetune():
    file = request.files.get("file")
    suffix = request.form.get("suffixName", "")
    api_key = request.form.get("apiKey", "")
    # Never print the user's API key (the old code logged it in full).
    print({"file": getattr(file, "filename", None), "suffix": suffix, "apiKey": mask_key(api_key)})
    if not file or not api_key:
        return jsonify({"error": "file and apiKey are required"}), 400
    try:
        model_id = fine_tune_model(file, suffix, api_key)
        return jsonify({"model_id": model_id})
    except Exception as e:
        print({"error": str(e)})
        return jsonify({"error": str(e)}), 500


@app.route("/api/inject_to_vector_db", methods=["POST"])
def inject_to_vector_db():
    # request.files["file"] used to crash when only a URL was sent,
    # so the URL branch below could never run.
    file = request.files.get("file")
    database_choice = request.form.get("database", "")
    url = (request.form.get("url") or "").strip()
    if not database_choice:
        return jsonify({"error": "database is required"}), 400
    done = {"message": f"Data has been successfully injected into {database_choice}."}

    try:
        if file and file.filename:
            name = safe_filename(file.filename)
            extension = file_extension(name)
            if extension not in ALLOWED_UPLOADS:
                return jsonify({"error": "Upload a .pdf or .csv file"}), 400
            with tempfile.TemporaryDirectory() as temp_dir:
                path = os.path.join(temp_dir, name)
                file.save(path)
                if extension == "pdf":
                    if database_choice == "faiss":
                        inject_to_faiss(path)
                    else:
                        inject_to_pinecone(path)
                else:
                    inject_csv(path, database_choice)
            return jsonify(done)
        if url:
            inject_url(url, database_choice)
            return jsonify(done)
        return jsonify({"error": "Send a file or a url"}), 400
    except Exception as e:
        print({"error": str(e)})
        return jsonify({"error": str(e)}), 500


@app.route("/api/chat_with_pdfs", methods=["POST"])
def chat_with_pdfs():
    question = (request.form.get("question") or "").strip()
    file = request.files.get("file")
    if not question:
        return jsonify({"error": "question is required"}), 400
    try:
        if file and file.filename:
            with tempfile.TemporaryDirectory() as temp_dir:
                file.save(os.path.join(temp_dir, safe_filename(file.filename)))
                answer, images_base64 = answer_pdf(question, temp_dir)
        else:
            answer, images_base64 = answer_only(question)
        return jsonify({"result": answer, "relevant_images": images_base64})
    except Exception as e:
        print({"error": str(e)})
        return jsonify({"error": str(e)}), 500


@app.route("/api/submit_feedback", methods=["POST"])
def submit_feedback():
    data = request.get_json(silent=True) or {}
    if "message_id" not in data or "response" not in data or "feedback" not in data:
        return jsonify({"error": "Invalid data format"}), 400
    save_feedback_to_csv(data["message_id"], data["response"], data["feedback"])
    return jsonify({"success": True})


@app.route("/api/submit_report", methods=["POST"])
def submit_report():
    data = request.get_json(silent=True) or {}
    if "message_id" not in data or "response" not in data:
        return jsonify({"error": "Invalid data format"}), 400
    save_report_to_csv(data["message_id"], data["response"])
    return jsonify({"success": True})


@app.route("/api/report_generation", methods=["POST"])
def report_generate():
    data = request.get_json(silent=True) or {}
    try:
        no_of_msg = clamp_report_count(data.get("number"), config.MAX_REPORT_MESSAGES)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    try:
        report_generation(no_of_msg)
        return jsonify({"message": "Report was successfully generated"})
    except Exception as e:
        print({"error": str(e)})
        return jsonify({"error": str(e)}), 500


@app.route("/api/evaluation", methods=["POST"])
def evaluate_model():
    model = request.form.get("model_name")
    api_key = request.form.get("api_key")
    if not model or not api_key:
        return jsonify({"error": "model_name and api_key are required"}), 400
    try:
        results = evaluate_rag_using_ragas(model, api_key, "")
        return jsonify({"result": results})
    except Exception as e:
        print({"error": str(e)})
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=False, port=int(os.getenv("PORT", "5000")))
