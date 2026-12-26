import streamlit as st, numpy as np, pandas as pd, json, cv2
import tensorflow as tf
import matplotlib.pyplot as plt

st.set_page_config(page_title="Silk Cocoon Grader", layout="wide")
st.title("Silk Cocoon Quality Grading")

@st.cache_resource
def load():
    return tf.keras.models.load_model("cocoon_model.keras"), json.load(open("class_names.json"))
model, class_names = load()

def show(df):
    st.dataframe(df)
    c1, c2 = st.columns(2)
    c1.bar_chart(df["Count"])
    fig, ax = plt.subplots()
    ax.pie(df["Count"][df["Count"]>0], labels=df.index[df["Count"]>0], autopct="%1.1f%%")
    c2.pyplot(fig)

tab1, tab2 = st.tabs(["Upload images", "Daily batch report"])

with tab1:
    files = st.file_uploader("Cocoon images", type=["png","jpg","jpeg"], accept_multiple_files=True)
    if files:
        preds = []
        for f in files:
            img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
            img = cv2.cvtColor(cv2.resize(img,(128,128)), cv2.COLOR_BGR2RGB)
            p = model.predict(img[None].astype("float32"), verbose=0)[0]
            preds.append(class_names[int(np.argmax(p))])
        counts = pd.Series(preds).value_counts().reindex(class_names, fill_value=0)
        df = pd.DataFrame({"Count": counts, "Percent": (counts/len(preds)*100).round(2)})
        st.metric("Total", len(preds))
        show(df)

with tab2:
    st.write("Results from the 10,000 cocoon simulation")
    try:
        show(pd.read_csv("results.csv", index_col=0))
    except Exception:
        st.info("results.csv not found")
