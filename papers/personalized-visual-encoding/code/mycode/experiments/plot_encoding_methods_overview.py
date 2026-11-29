"""Draw the model architecture and fitted ensemble used in the main experiments."""
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

from assemble_adamw_report_figures import save

INK, GRAY, PURPLE, CORAL = "#29232D", "#FAF8F4", "#E7D8F1", "#F8D8CC"


def rough(artist):
    artist.set_sketch_params(.68, 36, 2.0)
    return artist


def box(ax, x, y, w, h, color):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.007,rounding_size=.017",
                           fc=color, ec=INK, lw=.95)
    ax.add_patch(rough(patch))


def arrow(ax, start, end):
    annotation = ax.annotate("", xy=end, xytext=start, arrowprops=dict(
        arrowstyle="-|>", color=INK, lw=1.0, shrinkA=0, shrinkB=0))
    rough(annotation.arrow_patch)


def image_icon(ax, x, y, w, h):
    ax.add_patch(rough(Rectangle((x, y), w, h, fc="white", ec=INK, lw=.9)))
    ax.add_patch(rough(Polygon([(x+.05*w,y+.10*h),(x+.36*w,y+.64*h),
                                (x+.57*w,y+.35*h),(x+.71*w,y+.57*h),
                                (x+.95*w,y+.10*h)], fc=PURPLE, ec=INK, lw=.65)))
    ax.add_patch(rough(Circle((x+.74*w,y+.76*h), .007, fc=CORAL, ec=INK, lw=.6)))


def stack_icon(ax, x, y, w, h):
    for offset in (.022,.011,0):
        ax.add_patch(rough(Rectangle((x+offset,y+offset*.65),w,h,fc=PURPLE if offset else GRAY,ec=INK,lw=.65)))
    for k in (1,2):
        ax.plot([x+k*w/3]*2,[y,y+h],c=INK,lw=.35,alpha=.6)
        ax.plot([x,x+w],[y+k*h/3]*2,c=INK,lw=.35,alpha=.6)


def brain(ax, x, y, w, h):
    outline = [(0.06,.43),(.04,.67),(.16,.86),(.29,.84),(.37,.99),(.54,.97),(.62,.88),
               (.76,.95),(.94,.78),(.92,.65),(1.0,.50),(.89,.31),(.76,.32),
               (.71,.18),(.52,.15),(.44,.26),(.29,.18),(.14,.26),(.06,.43)]
    patch = Polygon([(x+a*w,y+b*h) for a,b in outline], closed=True, fc=PURPLE, ec=INK, lw=.9)
    ax.add_patch(rough(patch))
    for points in [[(.18,.62),(.27,.74),(.37,.67),(.45,.78)],
                   [(.41,.41),(.55,.52),(.51,.64),(.63,.72)],
                   [(.61,.43),(.72,.52),(.83,.49),(.87,.60)]]:
        coords = [(x+a*w,y+b*h) for a,b in points]
        ax.add_patch(rough(PathPatch(Path(coords,[Path.MOVETO]+[Path.CURVE4]*3),fc="none",ec=INK,lw=.65)))
    ax.add_patch(rough(Circle((x+.74*w,y+.41*h),.009,fc=CORAL,ec=INK,lw=.55)))


def main():
    plt.rcParams.update({"font.family":"Arial","pdf.fonttype":42,"svg.fonttype":"none","text.color":INK})
    fig, (ax, ens) = plt.subplots(2,1,figsize=(190/25.4,146/25.4),
                                   gridspec_kw={"height_ratios":[1,1.16]})
    fig.subplots_adjust(left=.028,right=.975,top=.954,bottom=.045,hspace=.16)
    for axis, letter, title in [(ax,"a","Individual visual encoding"),(ens,"b","Linear ensemble calibration")]:
        axis.set(xlim=(0,1),ylim=(0,1))
        axis.set_axis_off()
        axis.text(.005,.99,letter,fontsize=12,fontweight="bold",va="top")
        axis.text(.045,.99,title,fontsize=11,fontweight="bold",va="top")

    image_icon(ax,.025,.486,.056,.166)
    ax.text(.053,.429,"RGB image",ha="center",fontsize=7,fontweight="bold")
    ax.text(.053,.366,"227 × 227 × 3",ha="center",fontsize=6.5)
    box(ax,.096,.242,.780,.571,"#FBF5EB")
    ax.text(.480,.765,"ResNet-50 feature extractor and readout",ha="center",fontsize=8.1,fontweight="bold")
    layers = [
        (.108,.105,"Stem","7 × 7 conv, 64, s2\n3 × 3 max pool, s2"),
        (.231,.095,"Conv2_x","1 × 1 conv, 64\n3 × 3 conv, 64\n1 × 1 conv, 256"),
        (.344,.095,"Conv3_x","1 × 1 conv, 128\n3 × 3 conv, 128\n1 × 1 conv, 512"),
        (.457,.095,"Conv4_x","1 × 1 conv, 256\n3 × 3 conv, 256\n1 × 1 conv, 1,024"),
        (.570,.095,"Conv5_x","1 × 1 conv, 512\n3 × 3 conv, 512\n1 × 1 conv, 2,048"),
        (.683,.091,"Global max pool","8 × 8 → 1 × 1"),
        (.792,.075,"Linear","2,048 → 1"),
    ]
    for k,(x,w,title,config) in enumerate(layers):
        box(ax,x,.385,w,.31,PURPLE if k < 5 else CORAL)
        ax.text(x+w/2,.658,title,ha="center",va="top",fontsize=7.1,fontweight="bold")
        ax.text(x+w/2,.504,config,ha="center",va="center",fontsize=6.0,linespacing=1.25)
        prev = layers[k-1][0]+layers[k-1][1] if k else .084
        arrow(ax,(prev+.006,.54),(x-.005,.54))
    for x,w,blocks in [(.231,.095,3),(.344,.095,4),(.457,.095,6),(.570,.095,3)]:
        stack_icon(ax,x+w/2-.025,.698,.040,.042)
        ax.text(x+w/2,.30,f"× {blocks} blocks",ha="center",fontsize=6.4)
    arrow(ax,(.871,.54),(.898,.54))
    brain(ax,.900,.407,.083,.254)
    ax.text(.941,.30,"Predicted ROI\nresponse",ha="center",fontsize=6.6)
    ax.text(.108,.145,"One model is fitted per participant and ROI against measured fMRI responses.",fontsize=7)

    image_icon(ens,.030,.465,.075,.22)
    ens.text(.069,.393,"Target image",ha="center",fontsize=7)
    ens.text(.069,.332,"Participant i",ha="center",fontsize=6.5)
    ens.text(.311,.860,"Frozen source Individual models",ha="center",fontsize=8.3,fontweight="bold")
    box(ens,.582,.185,.244,.641,"#FFF5D9")
    ensemb_y = [.706,.507,.283]
    for y, label, idx in zip(ensemb_y,["Source participant 1","Source participant 2","Source participant n"],["1","2","n"]):
        arrow(ens,(.117,.568),(.193,y))
        box(ens,.204,y-.057,.220,.122,PURPLE)
        stack_icon(ens,.216,y-.033,.026,.050)
        ens.text(.327,y+.005,label,ha="center",va="center",fontsize=7.0)
        arrow(ens,(.433,y),(.565,y))
        ens.text(.503,y+.029,"ROI prediction",ha="center",fontsize=6)
        ens.text(.590,y,rf"$\hat{{y}}_{{{idx}}}\times\beta_{{i,{idx}}}$",va="center",fontsize=9)
    ens.scatter([.31]*3,[.377,.394,.411],s=2.2,color=INK)
    ens.plot([.666,.689,.689,.666],[.733,.733,.250,.250],color=INK,lw=1)
    ens.text(.747,.541,r"$\Sigma\; + \;\beta_{i,0}$",ha="center",va="center",fontsize=10)
    ens.text(.706,.199,"OLS weights and intercept",ha="center",fontsize=6.7)
    arrow(ens,(.832,.512),(.880,.512))
    brain(ens,.884,.413,.092,.228)
    ens.text(.929,.350,"Predicted ROI response\nfor participant i",ha="center",fontsize=6.6)
    ens.text(.033,.104,"Fit ensemble weights with the target participant’s image–fMRI pairs. Source weights stay frozen.",fontsize=7)
    ens.text(.033,.041,"Within-dataset ensembles use 7 NSD or 4 LAION source models.",fontsize=7)
    save(fig,"Figure1_Encoding_Methods_Overview")


if __name__=="__main__":
    main()
