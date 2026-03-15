
from flask import Flask,render_template,request
from generate_text import generate_text

app = Flask(__name__)

@app.route("/",methods=["GET","POST"])
def index():
    output=""
    if request.method=="POST":
        seed=request.form["text"]
        output=generate_text(seed)
    return render_template("index.html",output=output)

if __name__=="__main__":
    app.run(debug=True)
