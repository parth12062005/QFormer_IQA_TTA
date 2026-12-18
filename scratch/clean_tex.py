import re

with open("/home/ovais/QFormer_IQA_TTA/tta_council_story_and_analysis.tex", "r") as f:
    text = f.read()

# 1. Fix Bibliography corrupted entries
clean_bib = r"""\bibliographystyle{IEEEtran}
\begin{thebibliography}{10}

\bibitem{gu2020giqa}
J.~Gu, H.~Cai, H.~Chen, X.~Ye, J.~Ren, and C.~Dong,
\newblock ``GIQA: Generated image quality assessment,''
\newblock in \emph{Proc. Eur. Conf. Comput. Vis. (ECCV)}, 2020, pp. 369--385.

\bibitem{saha2023agiqa20k}
A.~Saha, S.~Mishra, and A.~Bovik,
\newblock ``AGIQA-20K: Towards a general quality assessment database for AI-generated images,''
\newblock \emph{IEEE Trans. Pattern Anal. Mach. Intell.}, 2023.

\bibitem{zhang2024evalmi}
Z.~Zhang, C.~Li, and W.~Lin,
\newblock ``EvalMI-50K: Multi-modal benchmark for AI-generated image quality assessment,''
\newblock in \emph{Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)}, 2024.

\bibitem{li2023blip2}
J.~Li, D.~Li, S.~Savarese, and S.~Hoi,
\newblock ``BLIP-2: Bootstrapping language-image pre-training with frozen large language models,''
\newblock in \emph{Proc. Int. Conf. Mach. Learn. (ICML)}, 2023.

\bibitem{wang2020tent}
D.~Wang, E.~Shelhamer, S.~Liu, B.~Olshausen, and T.~Darrell,
\newblock ``Tent: Fully test-time adaptation by entropy minimization,''
\newblock in \emph{Proc. Int. Conf. Learn. Represent. (ICLR)}, 2021.

\bibitem{zhang2022memo}
M.~Zhang, S.~Levine, and C.~Finn,
\newblock ``MEMO: Test-time robustness via marginal entropy minimization,''
\newblock in \emph{Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)}, 2022.

\bibitem{wu2023hpdv2}
X.~Wu, E.~Hao, K.~Sun, Y.~Chen, F.~Zhu, R.~Zhao, and H.~Li,
\newblock ``Human preference score v2: A benchmark for evaluating human preferences on text-to-image synthesis,''
\newblock \emph{arXiv preprint arXiv:2306.09341}, 2023.

\bibitem{fang2023eva}
Y.~Fang, W.~Wang, B.~Xie, Q.~Sun, L.~Wu, X.~Wang, T.~Huang, X.~Wang, and Y.~Cao,
\newblock ``EVA: Exploring the limits of masked visual representation learning at scale,''
\newblock in \emph{Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)}, 2023.

\end{thebibliography}"""

# Replace the entire bibliography block safely
start_idx = text.find(r"\bibliographystyle{IEEEtran}")
end_str = r"\end{thebibliography}"
end_idx = text.find(end_str)
if start_idx != -1 and end_idx != -1:
    text = text[:start_idx] + clean_bib + text[end_idx + len(end_str):]
    print("Replaced bibliography safely.")

# 2. Convert \begin{tabularx}{\textwidth}{...} to \resizebox{\textwidth}{!}{\begin{tabular}{...} and \end{tabularx} to \end{tabular}}
def fix_table(m):
    cols = m.group(1)
    return r"\resizebox{\textwidth}{!}{\begin{tabular}{" + cols + "}"

text = re.sub(r"\\begin\{tabularx\}\{\\textwidth\}\{([^}]+)\}", fix_table, text)
text = text.replace(r"\end{tabularx}", r"\end{tabular}}")

# 3. Fix any long inline text wrapping issues
text = text.replace(
    r"\texttt{evalmi_20k_4desc_linear50_embeddings.pt}",
    r"\texttt{evalmi\_20k\_4desc\_linear50\_embeddings.pt}"
)
text = text.replace(
    r"\texttt{galleries_4aspect_3000.pt}",
    r"\texttt{galleries\_4aspect\_3000.pt}"
)

with open("/home/ovais/QFormer_IQA_TTA/tta_council_story_and_analysis.tex", "w") as f:
    f.write(text)

print("Finished processing.")
