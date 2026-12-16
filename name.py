    splits = stratified_indices(rows)
    metrics = []
    predictions = []
    for mode in ("gcn", "gcn_beta0", "gcn_beta1", "gcn_triangles", "topology_only", "triangle_count", "degree_edges"):
        for seed in TRAIN_SEEDS:
            rng = np.random.default_rng(seed + 800)
            t0 = time.perf_counter()
            if mode in ("topology_only", "triangle_count", "degree_edges"):
                if mode == "topology_only":
                    F = beta1[:,None]
                elif mode == "triangle_count":
                    F = triangles[:,None]
                else:
                    F = np.repeat([[DEGREE,N*DEGREE//2]],len(y),axis=0)
                model = LogisticRegression(C=1000,solver="lbfgs",max_iter=1000)
                model.fit(F[splits["train"]],y[splits["train"]])
                get_score = lambda ids: model.predict_proba(F[ids])[:,1]
            else:
                model = GCN(seed, topological=(mode in ("gcn_beta1","gcn_triangles")),
                            topo_zero_only=(mode == "gcn_beta0"))
                # 11 - beta1 is a monotone transform of the topological feature;
                # in this controlled graph family it equals triangle count.
                feats = (rank2 if mode == "gcn_beta1" else triangles if mode == "gcn_triangles"
                         else beta0 if mode == "gcn_beta0" else np.zeros(len(y)))
                for epoch in range(EPOCHS):
                    order = rng.permutation(splits["train"])
                    for ids in np.array_split(order, 5):
                        model.train_step(A[ids], feats[ids], y[ids])
                get_score = lambda ids: model.forward(A[ids], feats[ids])[0][:,0]
            seconds = time.perf_counter() - t0
            for split in ("val", "test"):
                ids = splits[split]
                score = get_score(ids)
                result = measure(y[ids], score)
                metrics.append({"mode": mode, "seed": seed, "split": split,
                                "seconds": round(seconds, 4), **result})
                for k, value in zip(ids, score):
                    predictions.append({"mode": mode,"seed": seed,"split":split,
                                        "graph_id":int(k), "label":int(y[k]),"score":float(value)})

    # Group summaries and exact finite/infinite persistence counts.
    table = {}
    for label in (0,1):
        rr = [r for r in rows if r["label"] == label]
        table[str(label)] = {"n":len(rr),
                             "triangles_mean":float(np.mean([r["triangles"] for r in rr])),
                             "beta1_mean":float(np.mean([r["beta1"] for r in rr])),
                             "beta1_min":int(min(r["beta1"] for r in rr)),
                             "beta1_max":int(max(r["beta1"] for r in rr)),
                             "infinite_H1_mean":float(np.mean([sum(np.isinf(d) for b,d in r["intervals"][1]) for r in rr]))}
    # Class-balanced test-label permutation control for the fitted topology-only
    # scores; no model refitting, so this tests assignment rather than training.
    test_id = splits["test"]
    test_scores = np.array([r["score"] for r in predictions if r["mode"]=="topology_only"
                            and r["seed"]==TRAIN_SEEDS[0] and r["split"]=="test"])
    assert len(test_scores)==len(test_id)
    perm_rng=np.random.default_rng(6001)
    perm_acc=[accuracy_score(perm_rng.permutation(y[test_id]),test_scores >= .5) for _ in range(10000)]
    permutation={"n":10000,"mean_accuracy":float(np.mean(perm_acc)),
                 "central_95_percentile_interval":[float(x) for x in np.quantile(perm_acc,[.025,.975])],
                 "max_accuracy":float(max(perm_acc)),
                 "empirical_p_for_100_percent":float((1+sum(x>=1.0 for x in perm_acc))/(1+len(perm_acc)))}
    summary = {"data_seed":DATA_SEED,"split_seed":SPLIT_SEED,"train_seeds":TRAIN_SEEDS,
               "python_version":platform.python_version(),"numpy_version":np.__version__,
               "sklearn_version":sklearn.__version__,
               "n_vertices":N,"degree":DEGREE,"edges":N*DEGREE//2,
               "n_samples":len(rows),"proposals":proposals,"dataset_seconds":generation_seconds,
               "splits":{k:{"n":len(ids),"positive":int(y[ids].sum())} for k,ids in splits.items()},
               "classes":table,"results":metrics,"test_label_permutation":permutation,
               "note":"Synthetic triangle-presence labels proxy only; no real threat traffic or external dataset."}
    HERE.mkdir(parents=True, exist_ok=True)
    (HERE / "results.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(HERE / "graphs_and_splits.npz",
                        adjacency=np.stack([r["A"] for r in rows]).astype(np.uint8),
                        labels=y.astype(np.uint8),
                        triangles=triangles.astype(np.uint8),
                        beta0=beta0.astype(np.uint8),beta1=beta1.astype(np.uint8),
                        train_indices=splits["train"],val_indices=splits["val"],
                        test_indices=splits["test"])
    (HERE / "filtration_intervals.json").write_text(json.dumps([
        {"graph_id":i, "H0":[[b,None if np.isinf(d) else d] for b,d in r["intervals"][0]],
         "H1":[[b,None if np.isinf(d) else d] for b,d in r["intervals"][1]]}
        for i,r in enumerate(rows)]))
    with (HERE / "predictions.csv").open("w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=predictions[0].keys());w.writeheader();w.writerows(predictions)
    with (HERE / "dataset_metadata.csv").open("w",newline="") as f:
        w = csv.writer(f);w.writerow(["graph_id","split","label","triangles","beta0","beta1","rank_boundary2","h1_finite_count"])
        split_by_id = {int(i):name for name,ids in splits.items() for i in ids}
        for i,r in enumerate(rows):
            w.writerow([i,split_by_id[i],r["label"],r["triangles"],r["beta0"],r["beta1"],r["rank2"],
                        sum(not np.isinf(d) for b,d in r["intervals"][1])])
    # Two monochrome figures for the manuscript.
    plt.rcParams.update({"font.family":"serif","font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    thresholds = np.linspace(0,1,41)
    fig,ax = plt.subplots(figsize=(5.3,3.2))
    for label,ls,marker in ((0,"-","o"),(1,"--","s")):
        subset=[r for r in rows if r["label"]==label]
        curves=np.array([[betti_at(r["intervals"],float(t),1) for t in thresholds] for r in subset])
        ax.plot(thresholds,curves.mean(0),ls,color="black",linewidth=1.7,marker=marker,
                markevery=8,markersize=3, label=("No triangles" if label==0 else "One or more triangles"))
    ax.set(xlabel="Edge-filtration threshold",ylabel="Mean first Betti number (H1)",xlim=(0,1))
    ax.legend(frameon=False,loc="upper left");fig.tight_layout()
    fig.savefig(HERE / "betti_curves.pdf");fig.savefig(HERE / "betti_curves.png",dpi=250);plt.close(fig)
    names=["GCN","GCN + H0","GCN + H1","GCN + triangles","H1 only","Degree + edge count"]
    modes=["gcn","gcn_beta0","gcn_beta1","gcn_triangles","topology_only","degree_edges"]
    means=[];sd=[]
    for mode in modes:
        vals=[r["accuracy"] for r in metrics if r["mode"]==mode and r["split"]=="test"]
        means.append(np.mean(vals));sd.append(np.std(vals,ddof=1))
    fig,ax=plt.subplots(figsize=(5.6,3.15))
    ax.barh(range(len(modes)),means,xerr=sd,color=["white","0.8","0.3","0.6","white","0.9"],
            hatch=["////","...","","xx","\\\\",""],edgecolor="black",capsize=3)
    ax.set_yticks(range(len(modes)),names);ax.invert_yaxis();ax.set(xlim=(0,1.08),xlabel="Test accuracy (five optimization seeds)")
    ax.axvline(.5,color="black",linestyle=":",linewidth=1)
    fig.tight_layout();fig.savefig(HERE / "diagnostic_accuracy.pdf");fig.savefig(HERE / "diagnostic_accuracy.png",dpi=250);plt.close(fig)
    print(json.dumps({"dataset_seconds":generation_seconds,"class_summary":table,"permutation":permutation,
                      "test_accuracy":{m:[r["accuracy"] for r in metrics if r["mode"]==m and r["split"]=="test"] for m in modes},
                      "test_auroc":{m:[r["auroc"] for r in metrics if r["mode"]==m and r["split"]=="test"] for m in modes}},indent=2))
    print(f"\nSaved full results and figures in {HERE}")


if __name__ == "__main__":
    run()
