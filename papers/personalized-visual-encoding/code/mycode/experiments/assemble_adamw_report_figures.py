"""Summarize completed AdamW runs and rebuild the paper-style comparison figures."""
from pathlib import Path
import re
import sys

import fitz

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "replication_figure2"))
import make_figure2_from_results as fig2
from make_nsd_exact_paper_figures import conover_pairs, bh_adjust, star_text

OUT = ROOT / "output/adamw_accum1_results/final_training_figures"
INPUT = OUT / "source"
ROI = ("FFA1", "EBA", "PPA", "V1v")
KEYS = ["subject", "roi", "model", "train_size"]
SIZES = set(fig2.TRAIN_SIZES)
MAPPING = dict(zip(
    ("individual_20k", "scratch", "finetuned", "linear_ensemble", "average_ensemble"),
    fig2.MODEL_ORDER,
))
LABELS = (*fig2.MODEL_ORDER, "Across NC", "Within NC")
COLORS = fig2.COLORS | {"Across NC": "#5A5A5A", "Within NC": "#C8A96B"}


def read_grid(folder, pattern, count, **columns):
    files = sorted(folder.glob(pattern))
    if len(files) != count:
        raise ValueError(f"{folder}: expected {count} files, found {len(files)}")
    return pd.concat((pd.read_csv(file).assign(**columns) for file in files), ignore_index=True)


def paired_p(delta):
    return float(stats.wilcoxon(delta, method="exact").pvalue) if np.any(delta) else 1.0


def holm(values):
    values = np.asarray(values)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(1., np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1)))
    return adjusted


def save(figure, name):
    for extension in ("png", "pdf", "svg"):
        figure.savefig(OUT / f"{name}.{extension}", dpi=600)
    plt.close(figure)


def set_learning_curve_size(stem):
    width, height = 148.1, 111.3
    pdf = stem.with_suffix(".pdf")
    with fitz.open(pdf) as source, fitz.open() as report:
        page = report.new_page(width=width * 72 / 25.4, height=height * 72 / 25.4)
        page.show_pdf_page(page.rect, source, 0)
        page.get_pixmap(dpi=600).save(stem.with_suffix(".png"))
        pdf_bytes = report.tobytes(deflate=True)
    pdf.write_bytes(pdf_bytes)
    svg = stem.with_suffix(".svg")
    content = svg.read_text()
    content = re.sub(r'(<svg[^>]*?)width="[^"]+" height="[^"]+"',
                     rf'\g<1>width="{width}mm" height="{height}mm"', content, count=1)
    svg.write_text(content)


def report_robustness(dataset, n):
    runs = []
    for seed in range(20261124, 20261129):
        for method in ("scratch", "finetuned"):
            pattern = "S*_*.csv" if dataset == "nsd" else "res_*.csv"
            d = read_grid(INPUT / f"{dataset}_robustness/seed_{seed}/{method}", pattern, n*4,
                          model=MAPPING[method], repeat_seed=seed)
            if dataset == "laion":
                assert d.subset_seed.eq(seed).all() and d.seed.eq(0).all()
            runs.append(d)
    data = pd.concat(runs, ignore_index=True)
    index = ["subject", "roi", "repeat_seed"]
    assert data.train_size.eq(300).all() and set(data.roi) == set(ROI) and np.isfinite(data.test_r).all()
    pair = data.pivot(index=index, columns="model", values="test_r").reset_index()
    assert len(pair) == n*4*5 and pair[["Scratch", "Fine-tuned"]].notna().all().all()
    pair["delta_r"] = pair["Fine-tuned"] - pair["Scratch"]
    values = ["Scratch", "Fine-tuned", "delta_r"]
    subjects = pair.groupby(["subject", "roi"])[values].mean()
    repeat_sd = pair.groupby(["subject", "roi"])[values].std()
    subjects = subjects.join(repeat_sd.add_suffix("_repeat_sd")).reset_index()
    groups = [("Four-ROI mean", subjects.groupby("subject").mean(numeric_only=True))] + list(subjects.groupby("roi"))
    rows = []
    for roi, group in groups:
        delta = group.delta_r.to_numpy()
        ci = stats.t.ppf(.975, n-1) * stats.sem(delta)
        rows.append(dict(roi=roi,n=n,scratch_mean=group.Scratch.mean(),finetuned_mean=group["Fine-tuned"].mean(),
                         mean_delta_r=delta.mean(),ci95_low=delta.mean()-ci,ci95_high=delta.mean()+ci,
                         n_positive=int((delta>0).sum()),p_exact=paired_p(delta),
                         scratch_mean_within_subject_repeat_sd=group.Scratch_repeat_sd.mean(),
                         finetuned_mean_within_subject_repeat_sd=group["Fine-tuned_repeat_sd"].mean(),
                         delta_mean_within_subject_repeat_sd=group.delta_r_repeat_sd.mean()))
    summary = pd.DataFrame(rows)
    summary.loc[1:, "p_holm_4roi"] = holm(summary.loc[1:, "p_exact"])
    pair.to_csv(OUT / f"{dataset}_robustness_300_seed_pairs.csv", index=False)
    subjects.to_csv(OUT / f"{dataset}_robustness_300_subjects.csv", index=False)
    summary.to_csv(OUT / f"{dataset}_robustness_300_summary.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(148.1/25.4, 111.3/25.4), sharey=True)
    dataset_label = {"nsd": "NSD", "laion": "LAION-fMRI"}[dataset]
    fig.suptitle(
        f"Prediction Accuracy Across Five 300-Pair Subsets in {dataset_label}",
        fontsize=10,
        fontweight="bold",
        y=.98,
    )
    fig.subplots_adjust(left=.13, right=.97, bottom=.11, top=.87, wspace=.26, hspace=.45)
    extent = pair[["Scratch", "Fine-tuned"]].to_numpy()
    for letter, roi, ax in zip("abcd", ROI, axes.flat):
        subset = pair.query("roi == @roi")
        by_subject = subjects.query("roi == @roi")
        for j, record in enumerate(by_subject.to_dict("records")):
            jitter = (j-(n-1)/2)*.026
            five = subset[subset.subject.eq(record["subject"])]
            ax.plot([jitter, 1+jitter], [record["Scratch"],record["Fine-tuned"]], color="#777777", alpha=.42, lw=.65)
            for x, method in enumerate(("Scratch", "Fine-tuned")):
                ax.vlines(x+jitter, five[method].min(), five[method].max(), color=COLORS[method], alpha=.60, lw=.72)
                ax.scatter(x+jitter, record[method], color=COLORS[method], marker=fig2.MARKERS[method], s=19, zorder=3)
        ax.set(xticks=[0,1],xticklabels=["Scratch","Fine-tuned"],xlim=(-.25,1.25),
               ylim=(np.floor(extent.min()*10)/10-.015,np.ceil(extent.max()*10)/10+.02))
        ax.set_title(roi, fontweight="bold", fontsize=10)
        ax.text(-.19,1.04,letter,transform=ax.transAxes,fontweight="bold",fontsize=12)
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(direction="out", labelsize=7)
        if letter in "ac":
            ax.set_ylabel("Prediction Accuracy (R)", fontsize=8, fontweight="bold")
    save(fig, f"Supplement_{dataset.upper()}_Robustness_300")
    return summary


def comparison_figure(nsd, laion, individual, small, noise_nsd):
    noise_laion = pd.read_csv(ROOT / "data/laion_voxelz_v1_main/noise_ceiling/noise_ceiling_subject_values.csv")
    posthoc = pd.read_csv(ROOT / "results/laion_voxelz_v1_adamw_accum1_20261123/paper_stats/fig3_pairwise_posthoc.csv")
    posthoc = posthoc[posthoc.roi.isin(ROI)].copy()
    posthoc["conover_q_fdr"] = pd.to_numeric(posthoc.conover_q_fdr)
    assert posthoc.groupby("roi").size().reindex(ROI).eq(21).all()
    assert not posthoc.duplicated(["roi", "model_a", "model_b"]).any()
    assert posthoc.conover_q_fdr.between(0, 1).all()
    names = MAPPING | {"across_nc": "Across NC", "within_nc": "Within NC"}
    linear = nsd.query("model == 'Linear ensemble'").rename(columns={"r":"replication_linear_r"})
    average = nsd.query("model == 'Average ensemble'").rename(columns={"r":"replication_average_r"})
    config = dict(individual=individual,small_all=small,linear_all=linear,average=average,noise=noise_nsd)
    contrasts, values, omnibus = [], [], []
    figure = plt.figure(figsize=(169.5/25.4,127.2/25.4))
    for ds,data,noise,x0 in [("NSD",nsd,noise_nsd,.008),("LAION",laion,noise_laion,.508)]:
        figure.add_artist(Rectangle((x0,.105),.484,.884,transform=figure.transFigure,fill=False,ec="#222222",lw=.55))
        figure.text(x0+.012,.97,"NSD subjects\n(in-distribution)" if ds=="NSD" else "LAION subjects\n(external replication)",
                    fontsize=8.4,fontweight="bold",va="top")
        for i,roi in enumerate(ROI):
            left=x0+.059+.235*(i%2); bottom=.533-.384*(i//2); height=.192
            ax=figure.add_axes([left,bottom,.176,height])
            letter="abcdefgh"[i+(4 if ds=="LAION" else 0)]
            figure.text(left-.047,bottom+height+.169,letter,fontsize=9,fontweight="bold",va="top")
            frame=data[data.roi.eq(roi) & data.train_size.isin([-1,0,300])].pivot(index="subject",columns="model",values="r")
            ceilings=noise[noise.roi.eq(roi)].set_index("subject").rename(columns={"across_subject_nc":"Across NC","within_subject_nc":"Within NC"})
            frame=frame.join(ceilings[["Across NC","Within NC"]])[list(LABELS)]
            n=len(frame)
            assert n==(8 if ds=="NSD" else 5) and np.isfinite(frame.to_numpy()).all()
            for j,model in enumerate(LABELS):
                sample=frame[model].to_numpy()
                ax.scatter(j+np.linspace(-.21,.21,n),sample,s=6.5,color=COLORS[model],alpha=.84,linewidths=0)
                ax.hlines(sample.mean(),j-.25,j+.25,color=COLORS[model],linestyles="dashed",lw=.7)
                values.extend((ds,s,roi,model,r) for s,r in frame[model].items())
            test=stats.friedmanchisquare(*frame.to_numpy().T)
            omnibus.append((ds,roi,n,test.statistic,test.pvalue,test.statistic/(n*6)))
            ymax=1. if roi=="PPA" or frame.to_numpy().max()>.8 else .8
            ymin=min(0.,np.floor(frame.to_numpy().min()/.2)*.2)
            ax.set(xlim=(-.64,6.64),ylim=(ymin,ymax),xticks=range(7),xticklabels=[""]*7,yticks=np.arange(ymin,ymax+.01,.2))
            ax.spines[["right","top"]].set_visible(False)
            ax.tick_params(direction="out",width=.6,length=2.6,pad=1.5)
            ax.set_xlabel(roi,fontweight="bold",labelpad=1)
            ax.set_ylabel("Prediction Accuracy (R)",fontweight="bold",fontsize=5.7,labelpad=2)
            if ds=="NSD":
                q=conover_pairs(config,roi)
            else:
                d=posthoc[posthoc.roi.eq(roi)]
                q = {(names.get(r.model_a, r.model_a), names.get(r.model_b, r.model_b)): r.conover_q_fdr
                     for r in d.itertuples()}
            contrasts.extend((ds,roi,left_model,right_model,value) for (left_model,right_model),value in q.items())
            plotted=[(0,1),(0,2),(0,3),(0,4),(1,2),(1,3),(2,3),(3,4),(4,5),(5,6)] if ds=="NSD" else [(0,6 if roi!="EBA" else 5),(1,3),(1,5),(2,5),(3,6)]
            levels=[]
            for j,k in sorted(plotted,key=lambda v:(v[1]-v[0],v[0])):
                stars=star_text(q.get((LABELS[j],LABELS[k]),q.get((LABELS[k],LABELS[j]),np.nan)))
                if not stars: continue
                level=next((idx for idx,row in enumerate(levels) if all(k<a or j>b for a,b in row)),len(levels))
                if level==len(levels): levels.append([])
                levels[level].append((j,k))
                y=1.045+.132*level
                ax.plot([j+.10,k-.10],[y,y],transform=ax.get_xaxis_transform(),color="#222222",lw=.48,clip_on=False)
                ax.annotate(stars,((j+k)/2,y),xycoords=ax.get_xaxis_transform(),xytext=(0,1.1),textcoords="offset points",
                            ha="center",va="bottom",fontsize=4.7,fontweight="bold",annotation_clip=False)
    figure.add_artist(Rectangle((.008,.012),.984,.075,transform=figure.transFigure,fill=False,ec="#222222",lw=.55))
    for j,model in enumerate(LABELS):
        x=.076+j*.1413
        figure.add_artist(Rectangle((x-.018,.053),.036,.017,transform=figure.transFigure,fc=COLORS[model],alpha=.78))
        text={"Across NC":"Across-subject NC","Within NC":"Within-subject NC"}.get(model,model)
        figure.text(x,.029,text,fontsize=6.15,ha="center",va="center")
    pd.DataFrame(values,columns=["dataset","subject","roi","model","r"]).to_csv(OUT/"figure3_subject_values.csv",index=False)
    pd.DataFrame(contrasts,columns=["dataset","roi","model_a","model_b","q_within_roi"]).to_csv(OUT/"figure3_posthoc.csv",index=False)
    friedman=pd.DataFrame(omnibus,columns=["dataset","roi","n","chi_square","p","kendall_w"])
    friedman["q_across_rois"]=friedman.groupby("dataset").p.transform(bh_adjust)
    friedman.to_csv(OUT/"figure3_friedman.csv",index=False)
    save(figure,"Figure3_NSD_and_LAION")


def main():
    plt.rcParams.update({"font.family":"Arial","font.size":5.5,"axes.linewidth":.65,"pdf.fonttype":42,"svg.fonttype":"path"})
    small = pd.concat([read_grid(INPUT/f"nsd_{m}","S*_*.csv",32) for m in ("scratch","finetuned")],ignore_index=True)
    assert len(small)==640 and set(small.train_size)==SIZES
    assert not small.duplicated(["subject","roi","method","train_size"]).any()
    assert small.groupby(["subject","roi","method"]).size().eq(10).all()
    assert np.isfinite(small.test_r).all()
    small.to_csv(OUT/"nsd_small_data_full_grid.csv",index=False)
    n = pd.read_csv(OUT.parent/"nsd_subject_accuracy.csv")
    individual=n.query("model == 'individual_20k'").rename(columns={"r":"test_r"})
    nsd=pd.concat([n,small.rename(columns={"method":"model","test_r":"r"})[KEYS+["r"]]],ignore_index=True)
    nsd["model"]=nsd.model.map(MAPPING)
    laion=pd.read_csv(OUT.parent/"laion_subject_accuracy.csv")
    laion["model"]=laion.model.map(MAPPING)
    noise_nsd=pd.read_csv(INPUT/"nsd_noise_ceiling_subject_values.csv")

    laion_f2_t = pd.read_csv(ROOT / "results/laion_voxelz_v1_adamw_accum1_20261123/paper_stats/fig2_curve_paired_t_fisherz.csv")
    laion_f2_t["model_label"] = laion_f2_t["model"].map(MAPPING)
    laion_f2_lookup = laion_f2_t.set_index(["roi", "model_label", "train_size"])

    for dataset, data in [("NSD", nsd),("LAION",laion)]:
        means=data.groupby(["roi","model","train_size"],as_index=False).r.agg(mean_r="mean",error_r="std")
        means.train_size=means.train_size.replace(-1,20000)
        stars=[]
        for (roi,model,size),group in data[data.train_size.gt(0)].groupby(["roi","model","train_size"]):
            if model not in fig2.STAR_Y[roi]: continue
            if dataset == "NSD":
                baseline=data[(data.roi.eq(roi)) & data.train_size.eq(-1)].set_index("subject").r
                delta=group.set_index("subject").r-baseline
                p=paired_p(delta)
                stars.append((roi,model,size,fig2.STAR_Y[roi][model],fig2.star_text(p),p))
            else:
                rec = laion_f2_lookup.loc[(roi, model, int(size))]
                p_holm = float(rec["fisher_z_p_holm_4roi"])
                p_raw = float(rec["fisher_z_p"])
                stars.append((roi,model,size,fig2.STAR_Y[roi][model],fig2.star_text(p_holm),p_holm,p_raw,"fisher_z_paired_t_holm_4roi"))
        if dataset == "NSD":
            tests=pd.DataFrame(stars,columns=["roi","model","train_size","y_r","stars","p_exact"])
        else:
            tests=pd.DataFrame(stars,columns=["roi","model","train_size","y_r","stars","p_holm_4roi","p_unadjusted","test_method"])
        means.to_csv(OUT/f"figure2_{dataset.lower()}_means.csv",index=False)
        tests.to_csv(OUT/f"figure2_{dataset.lower()}_tests.csv",index=False)
        stem=OUT/f"Figure2_{dataset}"
        labels = {"dense_tick": "Full", "dense_label": "Full Individual"} if dataset == "LAION" else {}
        fig2.render_preview(means,tests[tests.stars.ne("")],output_stem=stem,**labels)
        set_learning_curve_size(stem)
    plt.rcParams.update({"font.family":"Arial","font.size":5.5,"axes.linewidth":.65,"pdf.fonttype":42,"svg.fonttype":"path"})
    comparison_figure(nsd,laion,individual,small,noise_nsd)
    for dataset,n in [("nsd",8),("laion",5)]:
        print(dataset,report_robustness(dataset,n).to_string(index=False))


if __name__=="__main__":
    main()
