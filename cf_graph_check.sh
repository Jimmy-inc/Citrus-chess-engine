#!/bin/bash
# cf_graph_check.sh: builds v2cpp_graph/ (the bot's code + CUDA graphs for the
# torch lanes, V2CPP_CUDA_GRAPH=1) and checks it on one GPU: (1) the search
# tree with the graph on is identical to the tree with it off, one lane (where
# the search is deterministic), 20 positions x 1,600 sims, cf6m and the CNN;
# (2) nodes/s in the engine, 2 s a move, 8 moves of one game, with and
# without the graph, one and two lanes.
#   sbatch -p general --gres gpu:1 -c 4 --mem=16G --time=0:45:00 -o logs/cf_graph_check.out cf_graph_check.sh
cd ~/chessbot || exit 1
echo "== $(hostname) $(date)"
make -C v2cpp_graph 2>&1 | grep -E "error|V2CPP_CUDA" | cut -c1-160 | head -3
[ -x v2cpp_graph/v2cpp ] || { echo "build failed"; exit 1; }
cat > run_engine_v2cpp_graph.sh <<'EOS'
#!/bin/bash
# Launcher for v2cpp_graph/ (v2cpp_bot/ + CUDA graphs for the torch lanes, Nov 24).
# The graph is on only with V2CPP_CUDA_GRAPH=1 in the environment.
cd "$(dirname "$0")" || exit 1
exec v2cpp_graph/v2cpp "$@"
EOS
chmod +x run_engine_v2cpp_graph.sh

./.venv/bin/python - <<'EOF'
import random, chess
random.seed(7)
with open("logs/graph_positions.txt", "w") as f:
    for _ in range(20):
        b = chess.Board()
        for _ in range(random.randint(6, 40)):
            moves = list(b.legal_moves)
            if not moves: break
            b.push(random.choice(moves))
        if not b.is_game_over(): f.write(b.fen() + "\n")
EOF
echo "== 1. search trees, graph off vs on ($(wc -l < logs/graph_positions.txt) positions, 1,600 sims, one torch lane)"
for ck in checkpoints/cf6m_swa_fused.ts checkpoints/l12wk_cos_final.pt; do
  for g in 0 1 0; do
    V2CPP_CUDA_GRAPH=$g v2cpp_graph/v2cpp tree logs/graph_positions.txt 1600 --backend torch --ckpt $ck \
      > logs/graph_tree_$g.txt 2> logs/graph_tree_$g.err
    [ -f logs/graph_tree_0_first.txt ] || cp logs/graph_tree_0.txt logs/graph_tree_0_first.txt
    echo "   $ck graph=$g: $(tail -1 logs/graph_tree_$g.err | cut -c1-120)"
  done
  echo "   graph on vs off: $(diff logs/graph_tree_0_first.txt logs/graph_tree_1.txt > /dev/null && echo IDENTICAL || echo "$(diff logs/graph_tree_0_first.txt logs/graph_tree_1.txt | grep -c '^>') of 20 lines differ")"
  echo "   off vs off (control): $(diff logs/graph_tree_0_first.txt logs/graph_tree_0.txt > /dev/null && echo IDENTICAL || echo "$(diff logs/graph_tree_0_first.txt logs/graph_tree_0.txt | grep -c '^>') of 20 lines differ")"
  grep -h "CUDA graph" logs/graph_tree_*.err | head -2
  rm -f logs/graph_tree_0_first.txt
done

echo "== 2. the engine, 2 s a move, 8 moves (nodes/s per move; time of the first search in ms)"
search() {   # CHECKPOINT BACKEND GRAPH
  { echo uci; echo "setoption name Checkpoint value $1"; echo "setoption name Backend value $2"
    echo isready; m=""
    for mv in e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6; do
      echo "position startpos moves$m"; echo "go movetime 2000"; sleep 2.6; m="$m $mv"
    done; echo quit; } | V2CPP_CUDA_GRAPH=$3 ./run_engine_v2cpp_graph.sh 2>&1 | grep -E "^info depth|error|not running|CUDA graph" \
    | awk 'BEGIN{first=1} /error|not running|CUDA graph/{print; next}
           {for(i=1;i<=NF;i++){ if($i=="nps") printf "%s ", $(i+1); if($i=="time" && first){t=$(i+1); first=0}}} END{printf " | first search %s ms", t}'
  echo
}
for v in "checkpoints/cf6m_swa_fused.ts torch 0" "checkpoints/cf6m_swa_fused.ts torch 1" \
         "checkpoints/cf6m_swa_fused.ts torch+torch 1" \
         "checkpoints/l12wk_cos_final.pt torch 0" "checkpoints/l12wk_cos_final.pt torch 1" \
         "checkpoints/l12wk_cos_final.pt torch+torch 1"; do
  printf "%-44s" "$v:"; search $v
done
echo "== done $(date)"
