"""Export same-time cylinder pressure, phase and amplitude diagnostics."""
import numpy as np


def save_wake_plots(output, runs, phase, angular, *, include_total_and_viscous=False):
    import matplotlib.pyplot as plt

    styles = {
        "reference": ("Archived BDF2", "black"), "split_5ms": ("Split Oseen 5 ms", "#d45b27"),
        "split_2p5ms": ("Split Oseen 2.5 ms", "#237bb4"), "coupled_natural": ("Coupled Oseen, natural outlet", "#168153"),
        "coupled_zero": ("Coupled Oseen, zero outlet pressure", "#7949a0")
    }
    styles.update(O0=("O0 coupled Oseen","#d45b27"),P1=("P1 single Picard","#237bb4"),
                  N1=("N1 single Newton","#168153"),Nstar=("Converged Newton","#7949a0"))
    saved = []
    quantities = [("pressure_lift","Pressure lift coefficient"),
                  ("transverse_mode","Transverse pressure mode (m²/s²)")]
    if include_total_and_viscous:
        quantities.extend([("lift","Lift coefficient"),("viscous_lift","Viscous lift coefficient")])
    for quantity,label in quantities:
        fig,ax = plt.subplots(figsize=(8,3.6),layout="constrained")
        for mode,rows in runs.items():
            label_mode,color = styles[mode]
            ax.plot([r["time"] for r in rows],[r[quantity] for r in rows],label=label_mode,color=color)
        ax.set(xlabel="Physical time (s)",ylabel=label)
        ax.legend(frameon=False,fontsize=8)
        ax.grid(alpha=.2)
        path = output/f"{quantity}_history.png"
        fig.savefig(path,dpi=170)
        plt.close(fig)
        saved.append(path.name)

    for event,label in (("zero_crossings","Zero crossing offset (ms)"),("extrema","Extremum error in lift coefficient")):
        fig,ax = plt.subplots(figsize=(7.5,3.6),layout="constrained")
        for mode,rows in phase.items():
            label_mode,color = styles[mode]
            pairs = rows["lift"][event]["pairs"]
            x = [r["reference"]["time"] for r in pairs]
            y = [1000*r["offset_s"] if event=="zero_crossings" else
                 r["candidate"]["value"]-r["reference"]["value"] for r in pairs]
            ax.plot(x,y,marker="o",label=label_mode,color=color)
        ax.axhline(0.,color="black",lw=.8)
        ax.set(xlabel="Archived crossing or extremum time (s)",ylabel=label)
        ax.grid(alpha=.2)
        ax.legend(frameon=False,fontsize=8)
        path = output/("phase_offsets.png" if event=="zero_crossings" else "amplitude_errors.png")
        fig.savefig(path,dpi=170)
        plt.close(fig)
        saved.append(path.name)

    fig,axes=plt.subplots(1,len(angular["times"]),figsize=(9,3.6),sharey=True,layout="constrained",
                          squeeze=False)
    order = np.argsort(angular["theta"].ravel())
    for j,(ax,time) in enumerate(zip(axes[0],angular["times"],strict=True)):
        for name,fields in angular["sampled"].items():
            label,color = styles[name]
            ax.plot(np.degrees(angular["theta"].ravel()[order]),fields[j].ravel()[order],
                    label=label,color=color)
        ax.set(xlabel="Cylinder angle (degrees)",title=f"t = {time:.2f} s")
        ax.grid(alpha=.2)
    axes[0,0].set_ylabel("Kinematic pressure (m²/s²)")
    axes[0,-1].legend(frameon=False,fontsize=8)
    path=output/"cylinder_pressure.png"
    fig.savefig(path,dpi=170)
    plt.close(fig)
    saved.append(path.name)
    return saved
