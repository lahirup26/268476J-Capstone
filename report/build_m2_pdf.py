"""Build the M2 checkpoint PDF. Needs PyMuPDF (pip install pymupdf).

Usage: python report/build_m2_pdf.py "<video link>"
"""
import io
import sys
from pathlib import Path

import fitz

REPO = str(Path(__file__).resolve().parents[1])
FIG = "results/figures/"
OUT = REPO + "/report/M2_Technical_Checkpoint_268476J.pdf"
VIDEO = sys.argv[1] if len(sys.argv) > 1 else "[ADD VIDEO LINK]"

CSS = """
body { font-family: sans-serif; font-size: 10.5pt; line-height: 1.35; }
h1 { font-size: 17pt; margin: 0 0 4pt 0; }
h2 { font-size: 13pt; margin: 12pt 0 4pt 0; color: #1f3b63; }
p { margin: 0 0 6pt 0; }
li { margin: 0 0 2pt 0; }
table { border-collapse: collapse; margin: 4pt 0 8pt 0; }
th, td { border: 1px solid #999; padding: 2pt 4pt; font-size: 9pt; }
th { font-weight: bold; }
.cap { font-size: 9pt; color: #444; margin-bottom: 8pt; }
.sub { font-size: 11pt; color: #333; }
"""

def img(name, w, cap, folder=FIG):
    return f'<p><img src="{folder}{name}" width="{w}"/></p><p class="cap">{cap}</p>'

HTML = f"""
<h1>Credit Card Fraud Detection under Extreme Class Imbalance</h1>
<p class="sub">CS5998 Capstone Project, Perera A A L N (268476J)</p>

<table>
<tr><th>Item</th><th>Link</th></tr>
<tr><td>Code (GitHub)</td><td><a href="https://github.com/lahirup26/268476J-Capstone">https://github.com/lahirup26/268476J-Capstone</a></td></tr>
<tr><td>Demo video</td><td><a href="{VIDEO}">{VIDEO}</a></td></tr>
<tr><td>How to run</td><td>See README.md in the repository (8 steps, seed 42)</td></tr>
</table>

<h2>1. What is done</h2>
<table>
<tr><th>Item</th><th>Status</th><th>Files</th></tr>
<tr><td>Data preprocessing</td><td>Done</td><td>src/data.py, src/features.py, scripts/prepare_data.py</td></tr>
<tr><td>EDA</td><td>Done</td><td>notebooks/01_eda.ipynb</td></tr>
<tr><td>Baseline model</td><td>Done</td><td>Logistic Regression, scripts/train_baseline.py</td></tr>
<tr><td>Improved model</td><td>Done</td><td>Random Forest with SMOTE, scripts/train_random_forest.py</td></tr>
<tr><td>Unsupervised model</td><td>Done</td><td>Isolation Forest, scripts/train_isolation_forest.py</td></tr>
<tr><td>Architecture diagram</td><td>Done</td><td>docs/architecture.png</td></tr>
<tr><td>Scoring demo</td><td>Done</td><td>scripts/score.py</td></tr>
</table>

<h2>2. System architecture</h2>
{img("architecture.png", 480, "Figure 1. My pipeline from data download to results. The scaler and SMOTE are inside the model pipeline, so they only learn from the training data. I keep the test set aside and use it only once at the end.", "docs/")}

<h2>3. Data preprocessing</h2>
<p>I used the ULB credit card fraud dataset from Kaggle. It has 284,807 transactions and only 492 of them are fraud (0.172%). The download script also checks the number of rows, columns and frauds.</p>
<p>First I removed 1,081 duplicate rows (19 of them were fraud). I did this before the split, so the same row cannot end up in both training and test.</p>
<p>Then I split the data into 60% training, 20% validation and 20% test. The split is stratified with seed 42, so each part has the same fraud rate (284, 94 and 95 frauds).</p>
<p>I added some new features. The first one is hour of day, with sin and cos so that hour 23 and hour 0 are close. I also added rolling features for the last 1 minute, 10 minutes and 1 hour, like the number of transactions and the average amount. These only look at past transactions and never use the label, so there is no leakage.</p>
<p>V1 to V28 are already PCA features, so I left them as they are. I used RobustScaler for Time, Amount and my new features because Amount has big outliers.</p>
<p>For the imbalance I tried class weights and SMOTE. SMOTE brings fraud up to 10% of the normal class. It is a step inside the pipeline, so it only runs on the training folds.</p>

<h2>4. EDA</h2>
<p>I did the EDA only on the training split, so the validation and test data did not affect any of my decisions.</p>
{img("eda_hour_of_day.png", 400, "Figure 2. At night (around hours 2 to 4) there are very few transactions, but the fraud rate goes up to about 1.3%. In the daytime it is only about 0.1%. Because of this I added hour of day as a feature.")}
{img("eda_top_features_kde.png", 440, "Figure 3. V17, V14 and V12 are the features most related to fraud. For normal transactions they stay close to zero, but for fraud they spread far to the negative side. So fraud looks like outliers.")}
<p>There is only 1 fraud for every 598 normal transactions. If a model says "normal" every time it still gets 99.8% accuracy, so I do not use accuracy. I use PR-AUC, precision, recall and F1.</p>
<p>Most fraud amounts are small and many are under 10, but amount alone cannot separate fraud from normal.</p>
<p>The dataset has no card ID, so my rolling features show the overall traffic and not one card. They only show a small difference between fraud and normal. I will check if they really help with an ablation in M3.</p>

<h2>5. Models and evaluation</h2>
<p>My baseline is Logistic Regression, with and without class weights.</p>
<p>My improved model is Random Forest with 300 trees. I tried it with no balancing, with class weights and with SMOTE.</p>
<p>I also tried Isolation Forest, which does not use labels. To keep it label free, I flag the top 0.17% of anomaly scores in the training data, because that is the fraud rate.</p>
<p>I compared the models with 5-fold stratified cross validation on the training split and then on the validation split. I chose thresholds on the validation split only. I used the test split only once, in scripts/tune_threshold.py.</p>

<h2>6. Results</h2>
<p>Comparison of the imbalance methods (5-fold CV on the training split, threshold 0.5, mean values):</p>
<table>
<tr><th>Model</th><th>PR-AUC</th><th>Precision</th><th>Recall</th><th>F1</th></tr>
<tr><td>Logistic Regression</td><td>0.735</td><td>0.828</td><td>0.598</td><td>0.693</td></tr>
<tr><td>Logistic Regression + class weights</td><td>0.733</td><td>0.052</td><td>0.912</td><td>0.098</td></tr>
<tr><td>Random Forest</td><td>0.831</td><td>0.942</td><td>0.746</td><td>0.832</td></tr>
<tr><td>Random Forest + class weights</td><td>0.830</td><td>0.931</td><td>0.718</td><td>0.810</td></tr>
<tr><td><b>Random Forest + SMOTE</b></td><td><b>0.842</b></td><td>0.891</td><td><b>0.809</b></td><td><b>0.847</b></td></tr>
</table>
<p>Class weights did not really change PR-AUC. They mostly moved the threshold. With Logistic Regression, recall went up to 0.91 but there were 1,536 false alarms on the validation set. From this I learned that the threshold is as important as the model.</p>

<p>Final results on the test split (95 frauds in 56,746 transactions, used once):</p>
<table>
<tr><th>Model (threshold)</th><th>PR-AUC</th><th>Precision</th><th>Recall</th><th>F1</th><th>Caught</th><th>False alarms</th></tr>
<tr><td>Logistic Regression (0.5)</td><td>0.695</td><td>0.833</td><td>0.579</td><td>0.683</td><td>55 / 95</td><td>11</td></tr>
<tr><td>Logistic Regression (best F1, 0.145)</td><td>0.695</td><td>0.842</td><td>0.726</td><td>0.780</td><td>69 / 95</td><td>13</td></tr>
<tr><td><b>Random Forest + SMOTE (0.5)</b></td><td><b>0.826</b></td><td>0.947</td><td><b>0.758</b></td><td><b>0.842</b></td><td>72 / 95</td><td>4</td></tr>
<tr><td>Random Forest + SMOTE (best F1, 0.701)</td><td>0.826</td><td>0.972</td><td>0.726</td><td>0.831</td><td>69 / 95</td><td>2</td></tr>
<tr><td>Isolation Forest (top 0.17%)</td><td>0.102</td><td>0.191</td><td>0.179</td><td>0.185</td><td>17 / 95</td><td>72</td></tr>
</table>
<p>Random Forest with SMOTE is clearly better than the Logistic Regression baseline. It caught 72 out of 95 frauds with only 4 false alarms.</p>
<p class="cap" style="page-break-before: always">Figure 4. Precision-recall curves on the test split. Random guessing would give a PR-AUC of 0.0017.</p><p><img src="results/figures/final_test_pr_curves.png" width="250"/></p>

<h2>7. Problems I found</h2>
<ul>
<li>The thresholds I tuned on the validation set (about 0.70 for Random Forest) did not work as well on the test set. Recall dropped to 0.71 and 0.73, which is lower than with the default 0.5. The validation set has only 94 frauds, so it is too small to tune on. My test recall is 0.76, which is a bit below my target of 0.80.</li>
<li>Small frauds are hard to catch. In my demo, a fraud of 2.22 got a probability of 0.38 and was missed. Small test payments look like normal transactions.</li>
<li>Isolation Forest is weak on this data. It found 17 out of 95 frauds and gave 72 false alarms. Many frauds are not clear outliers.</li>
<li>My rolling features are weak because there is no card ID in the data.</li>
</ul>

<h2>8. Plan for M3</h2>
<ul>
<li>McNemar's test, to check if Random Forest is really better than Logistic Regression.</li>
<li>An ablation study on my new features and on the imbalance methods. I will also try Isolation Forest with only V1 to V28.</li>
<li>Choose the threshold using cross validation and a cost matrix, because missing a fraud costs more than a false alarm. I decided this after seeing the test results, and I will say this in the report.</li>
<li>Feature importance and an error analysis of the frauds that were missed.</li>
<li>The final report with the reproducibility checklist.</li>
</ul>
"""

story = fitz.Story(html=HTML, user_css=CSS, archive=fitz.Archive(REPO))
buf = io.BytesIO()
writer = fitz.DocumentWriter(buf)
rect = fitz.paper_rect("a4")
where = rect + (50, 50, -50, -50)
more = True
while more:
    dev = writer.begin_page(rect)
    more, _ = story.place(where)
    story.draw(dev)
    writer.end_page()
writer.close()

doc = fitz.open("pdf", buf.getvalue())
# the HTML renderer does not make clickable links, so add them over the URL text
for url in ["https://github.com/lahirup26/268476J-Capstone", VIDEO]:
    if url.startswith("http"):
        for r in doc[0].search_for(url, flags=0):  # flags=0 also matches the "fi" ligature
            doc[0].insert_link({"kind": fitz.LINK_URI, "from": r, "uri": url})
for i, page in enumerate(doc):
    page.insert_text((rect.width - 80, rect.height - 25), f"Page {i + 1}", fontsize=8, color=(0.4, 0.4, 0.4))
# shrink: downsample images to 150 dpi as JPEG, then compress and drop unused objects
doc.rewrite_images(dpi_threshold=160, dpi_target=150, quality=85)
doc.save(OUT, garbage=4, deflate=True, clean=True)
pages = len(doc)
doc.close()
print(OUT, pages, "pages,", round(Path(OUT).stat().st_size / 1e6, 2), "MB")
