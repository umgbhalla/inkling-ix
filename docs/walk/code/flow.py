import subprocess
_DOT = r'''
digraph L0 {
 rankdir=TB; newrank=true; nodesep=0.25; ranksep=0.28; fontname="Helvetica"; bgcolor="white";
 node [fontname="Helvetica", fontsize=11, style="filled", fillcolor="#FFFFFF", penwidth=1.1];
 edge [fontname="Helvetica", fontsize=9, color="#555555", arrowsize=0.6];
 // legend
 subgraph cluster_leg { label="legend"; fontsize=11; color="#BBBBBB";
  lg1 [label="data [shape]", shape=box, style="rounded,filled", fillcolor="#EAF4E4"];
  lg2 [label="x W  matmul\n(weights read)", shape=box, fillcolor="#F8C9C4", color="#C0392B", penwidth=2];
  lg3 [label="split", shape=invtrapezium, fillcolor="#FFF3C4"];
  lg4 [label="merge", shape=trapezium, fillcolor="#D6E4F5"];
  lg5 [label="elementwise", shape=box, fillcolor="#FFFFFF"];
  lg6 [label="state", shape=cylinder, fillcolor="#E5D3EC"];
  {rank=same; lg1; lg2; lg3; lg4; lg5; lg6;} }

 subgraph cluster_in { label="INPUT  (once per token)"; fontsize=13; color="#54A24B";
  ids [label="ids [7]", shape=box, style="rounded,filled", fillcolor="#EAF4E4"];
  emb [label="lookup row\nembed 201024 x 2304", shape=box, fillcolor="#F2F2F2"];
  en  [label="RMSNorm\nembed_norm", fillcolor="#DFF0D8", shape=box];
  x0  [label="x0 [7,2304]", shape=box, style="rounded,filled", fillcolor="#EAF4E4"];
  st0 [label="state\nB = []\nP = x0", shape=cylinder, fillcolor="#E5D3EC"];
  ids -> emb -> en -> x0 -> st0; }

 subgraph cluster_att { label="LAYER 0  ATTENTION  (local, window 1024)"; fontsize=13; color="#4C78A8";
  ain [label="depth mix\nB empty: s = P\n(no mixing at layer 0)", shape=box];
  an  [label="RMSNorm\nattn_norm", shape=box, fillcolor="#DFF0D8"];
  h   [label="h [7,2304]", shape=box, style="rounded,filled", fillcolor="#EAF4E4"];
  W6  [label="x W_qkvrgz\n2304 -> 8600\n39.6 MFLOP/tok, 39.6 MB", shape=box, fillcolor="#F8C9C4", color="#C0392B", penwidth=2];
  sp6 [label="split\ncolumns", shape=invtrapezium, fillcolor="#FFF3C4"];
  q  [label="q [7,24,128]", shape=box, style="rounded,filled", fillcolor="#DDE8F5"];
  k  [label="k [7,8,128]", shape=box, style="rounded,filled", fillcolor="#F6DADA"];
  v  [label="v [7,8,128]", shape=box, style="rounded,filled", fillcolor="#EADCF0"];
  r  [label="r [7,24,16]", shape=box, style="rounded,filled", fillcolor="#FBF1CC"];
  g  [label="gate [7,24,128]", shape=box, style="rounded,filled", fillcolor="#FDE3C8"];
  z  [label="sink z [7,24]", shape=box, style="rounded,filled", fillcolor="#EEEEEE"];
  qc [label="x scale\nclip |q| <= 22.6", shape=box];
  kv [label="conv 4 taps\n(k_sconv)\nmixes t-3..t", shape=box, fillcolor="#EADCF0"];
  kc [label="clip |k| <= 22.6", shape=box];
  vv [label="conv 4 taps\n(v_sconv)", shape=box, fillcolor="#EADCF0"];
  vn [label="rms = 1\nper head", shape=box];
  rc [label="x scale\nclip |r| <= 8", shape=box];
  rp [label="x proj\n16 -> 1024", shape=box, fillcolor="#F8C9C4", color="#C0392B"];
  bias [label="bias by distance\n[7,24,1024]", shape=box, style="rounded,filled", fillcolor="#FBF1CC"];
  qk [label="q . k / sqrt128\nper head, GQA\nk head = q head // 3", shape=box, fillcolor="#FFFFFF"];
  add [label="+ bias[t-j]\nmask future", shape=box];
  cat [label="append\nsink slot", shape=trapezium, fillcolor="#D6E4F5"];
  sm  [label="softmax\nover 7+1", shape=box, fillcolor="#FDE3C8"];
  spw [label="split", shape=invtrapezium, fillcolor="#FFF3C4"];
  drop [label="sink share\n-> value 0\n(dropped)", shape=box, fontcolor="#888888", color="#BBBBBB"];
  wv  [label="weights x v\n[24,7,7]x[7,128]", shape=box];
  sg  [label="sigmoid", shape=box];
  gm  [label="O x sigmoid(gate)\nper number", shape=box];
  hc  [label="merge 24 heads\n-> [7,3072]", shape=trapezium, fillcolor="#D6E4F5"];
  wo  [label="x wo_ud\n3072 -> 2304\n14.2 MFLOP/tok, 14.2 MB", shape=box, fillcolor="#F8C9C4", color="#C0392B", penwidth=2];
  ac  [label="conv 4 taps\n(attn_sconv)", shape=box, fillcolor="#EADCF0"];
  A   [label="A [7,2304]", shape=box, style="rounded,filled", fillcolor="#EAF4E4"];
  ain -> an -> h -> W6 -> sp6;
  sp6 -> q; sp6 -> k; sp6 -> v; sp6 -> r; sp6 -> g; sp6 -> z;
  q -> qc -> qk; k -> kv -> kc -> qk; v -> vv -> vn -> wv; r -> rc -> rp -> bias -> add;
  qk -> add -> cat; z -> cat [label="logit"]; cat -> sm -> spw; spw -> wv [label="[24,7,7]"]; spw -> drop;
  wv -> gm; g -> sg -> gm; gm -> hc -> wo -> ac -> A; }

 subgraph cluster_mlp { label="LAYER 0  MoE  (NVFP4 experts)"; fontsize=13; color="#E45756";
  mix [label="depth mix  (layer 0 = block border)\nsources [x0, A], query mlp_queries.0\nrmsnorm each -> score -> softmax over 2\nu = a0*x0n + a1*An", shape=box];
  mn  [label="RMSNorm\nmlp_norm", shape=box, fillcolor="#DFF0D8"];
  uh  [label="u^ [7,2304]", shape=box, style="rounded,filled", fillcolor="#EAF4E4"];
  rt  [label="x gate.W\n2304 -> 128\n0.6 MFLOP/tok", shape=box, fillcolor="#F8C9C4", color="#C0392B", penwidth=2];
  pk  [label="sigmoid + bias\ntop 8 of 128", shape=box];
  gw  [label="weights\n8*sig/sum(8)", shape=box];
  dsp [label="split / dispatch\neach token -> its 8 experts", shape=invtrapezium, fillcolor="#FFF3C4"];
  e1  [label="expert e (x8)\nquantize u^ to 4-bit\nx W13_e  2304 -> 2304\nsplit even/odd -> g, u\n4tanh(g/4) . sig(g) . 25tanh(u/25) . weight\nquantize to 4-bit\nx W2_e  1152 -> 2304\n~16 MFLOP each, ~4.5 MB each", shape=box, fillcolor="#F8C9C4", color="#C0392B", penwidth=2];
  sum [label="merge: sum\nover 8 experts", shape=trapezium, fillcolor="#D6E4F5"];
  mc  [label="conv 4 taps\n(mlp_sconv)", shape=box, fillcolor="#EADCF0"];
  F   [label="F [7,2304]", shape=box, style="rounded,filled", fillcolor="#EAF4E4"];
  mix -> mn -> uh -> rt -> pk; rt -> gw [label="sigmoid"]; pk -> gw [label="which 8"];
  uh -> dsp; pk -> dsp [label="idx [7,8]"]; dsp -> e1 [label="8 x [2304]"]; gw -> e1 [label="weight"]; e1 -> sum -> mc -> F; }

 subgraph cluster_res { label="RESIDUAL UPDATE  ->  state for layer 1"; fontsize=13; color="#B279A2";
  ra  [label="+\nA + F", shape=circle, fillcolor="#FFFFFF", fontsize=14];
  st1 [label="state after layer 0\nB = [ x0 ]   (block closed)\nP = A + F", shape=cylinder, fillcolor="#E5D3EC"];
  ra -> st1; }

 subgraph cluster_l1 { label="LAYER 1 START"; fontsize=13; color="#777777";
  l1  [label="depth mix\nsources [x0, P]\nquery attn_queries.0\n-> RMSNorm layers.1.attn_norm\n-> h1, then same as layer 0", shape=box, style="dashed,filled", fillcolor="#F7F7F7"];
 }
 st0 -> ain [label="P"];
 st0 -> mix [label="P = x0", style=dashed];
 A -> mix; A -> ra; F -> ra; st1 -> l1;
}
'''
def flow(path=None):
    import tempfile; path = path or tempfile.mktemp(suffix='.png')
    subprocess.run(['dot', '-Tpng', '-Gdpi=110', '-o', path], input=_DOT.encode(), check=True)
    im = plt.imread(path); h, w = im.shape[:2]
    fig = plt.figure(figsize=(w / 110, h / 110)); ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(im); ax.axis('off'); plt.show()
    print('Layer 0 as a dataflow graph: splits (yellow), merges (blue), weight matmuls (red), state (purple).')
    print('Ends where layer 1 starts: B = [x0], P = A + F.')
