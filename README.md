Proiect RNP – Auditul echității unui GNN pentru predicția legăturilor

Temă: Responsible AI in Socio-Technical Contexts – Echitate și bias
Subtemă: Auditul echității unui model Graph Neural Network pentru predicția legăturilor în rețele sociale și atenuarea biasului dintre comunități

DATE
Rețele sociale din colecția Stanford SNAP (McAuley & Leskovec, NIPS 2012):
- Facebook: https://snap.stanford.edu/data/ego-Facebook.html
- Twitter: https://snap.stanford.edu/data/ego-Twitter.html
Fișierele facebook_combined.txt și twitter_combined.txt se descarcă de pe SNAP și se pun în folderul data/.

RULARE
pip install -r requirements.txt
python s2.py --data data/facebook_combined.txt --results results_s2_facebook
python s2.py --data data/twitter_combined.txt --results results_s2_twitter

PROGRES

S1 – Pregătirea datelor
- Facebook: 4.039 noduri, 88.234 muchii, 14 comunități (Louvain), modularitate 0,83, 3,85% muchii inter-comunitate
- Twitter (subgraf BFS): 20.000 noduri, 468.944 muchii, 24 comunități, modularitate 0,67, 21,21% muchii inter-comunitate

S2 – Model GraphSAGE de bază
GraphSAGE cu 2 straturi (64 -> 32), decoder produs scalar, binary cross-entropy, Adam, 3 seed-uri.
- Facebook: AUC test = 0,9498 ± 0,0011
- Twitter: AUC test = 0,9035 ± 0,0014
