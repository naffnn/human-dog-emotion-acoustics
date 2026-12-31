"""Diagnostic views of the numerical results in Figures 3–4 and 6–8."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(out, source):
    plt.rcParams["pdf.fonttype"] = 42
    for name, key, value, lo, hi in [
        ("same_label_tests","emotion","human_minus_dog_z","ci_low","ci_high"),
        ("contrasts","contrast","delta_difference","CI_lower","CI_upper")]:
        d = pd.read_csv(source/(name+".csv"))
        fig, ax = plt.subplots(figsize=(8,6),layout="constrained")
        y = np.arange(len(d))
        ax.hlines(y,d[lo],d[hi],color="#317584")
        ax.scatter(d[value],y,color="#173550")
        ax.axvline(0,color="0.5",ls=":")
        ax.set_yticks(y,d.feature+"  "+d[key])
        ax.set_xlabel(value.replace("_"," ")+" (95% interval)")
        fig.savefig(out/(name+".pdf"))
        plt.close(fig)
    runs = pd.read_csv(source/"runs.csv")
    lr = runs[runs.classifier=="logistic_regression"]
    labels = ["angry","happy","sad"]
    cols = ["n_"+a+"_"+b for a in labels for b in labels]
    fig, axes = plt.subplots(2,2,figsize=(8,7),layout="constrained")
    for ax,(task,g) in zip(axes.flat,lr.groupby("direction",sort=False)):
        c = g[cols].to_numpy().reshape(-1,3,3)
        mat = (c/c.sum(axis=2,keepdims=True)).mean(axis=0)
        ax.imshow(mat,vmin=0,vmax=1,cmap="Blues")
        for (i,j),v in np.ndenumerate(mat):
            ax.text(j,i,f"{v:.2%}",ha="center",va="center",color="white" if v>.55 else "black")
        ax.set(xticks=range(3),yticks=range(3),xticklabels=labels,yticklabels=labels,
               title=task,xlabel="Predicted",ylabel="True")
    fig.savefig(out/"confusion.pdf")
    plt.close(fig)
    for name, table in [("classifiers",runs.pivot_table(index="classifier",columns="direction",values="macro_f1")),
                        ("metrics",lr.groupby("direction")[["accuracy","macro_precision","macro_recall","macro_f1"]].mean())]:
        table.to_csv(out/(name+".csv"))
        ax = table.plot.barh(figsize=(9,6),xlim=(0,1))
        ax.legend(loc="upper left",bbox_to_anchor=(1,1))
        ax.figure.savefig(out/(name+".pdf"),bbox_inches="tight")
        plt.close(ax.figure)
