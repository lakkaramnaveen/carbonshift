"""Generate paper/sigmetrics/refs.bib from the REFS lists of the workshop drafts.

Each REFS entry is a plain string "Authors. Title. Venue details, Year." The lists are read
with ast (the draft scripts are not executed), de-duplicated by title, and written as
@misc entries with author / title / howpublished / year, plus a stable key
(first author's surname + year + first title word). The keys are printed so that main.tex
can \\cite them.

Run: python scripts/build_bib.py
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = sorted((ROOT / "scripts").glob("build_workshop*.py"))
OUT = ROOT / "paper" / "sigmetrics" / "refs.bib"

# references used only by the paper (F31, the waterbed), in the same plain format
EXTRA = [
    "W. S. Vickrey. Congestion Theory and Transport Investment. American Economic Review 59(2), 251-260, 1969.",
    "G. Perino. New EU ETS Phase 4 Rules Temporarily Puncture Waterbed. Nature Climate Change 8(4), 262-264, 2018.",
    "K. E. Rosendahl. EU ETS and the Waterbed Effect. Nature Climate Change 9, 734-735, 2019.",
    "G. Perino, R. A. Ritz, A. van Benthem. Overlapping Climate Policies. NBER Working Paper 25643, 2019.",
    "European Parliament and Council. Directive (EU) 2023/959 amending Directive 2003/87/EC and Decision (EU) 2015/1814 on the Market Stability Reserve. Official Journal of the EU, 2023.",
    "European Commission. Publication of the Total Number of Allowances in Circulation in 2025 for the Purposes of the Market Stability Reserve. Communication C/2026/2957, 2026.",
    "J. Lopez Prol, W.-P. Schill. The Economics of Variable Renewable Energy and Electricity Storage. Annual Review of Resource Economics 13, 443-467, 2021.",
    "B. Acun, B. Lee, F. Kazhamiaka, K. Maeng, U. Gupta, M. Chakkaravarthy, D. Brooks, C.-J. Wu. Carbon Explorer: A Holistic Framework for Designing Carbon Aware Datacenters. ASPLOS, 2023.",
    "Council of the EU. ETS Market Stability Reserve: Council and Parliament Reach Provisional Agreement on Targeted Amendment. Press release, 21 October 2026.",
    "L. A. Barroso, U. Holzle. The Case for Energy-Proportional Computing. IEEE Computer 40(12), 33-37, 2007.",
    "N. Bashir, V. Gohil, A. Belavadi Subramanya, M. Shahrad, D. Irwin, E. Olivetti, C. Delimitrou. The Sunk Carbon Fallacy: Rethinking Carbon Footprint Metrics for Effective Carbon-Aware Scheduling. ACM SoCC, 542-551, 2024.",
    "H. Tropgen, R. Schone, T. Ilsche, D. Hackenberg. 16 Years of SPEC Power: An Analysis of x86 Energy Efficiency Trends. IEEE Cluster Workshops, 2024.",
    # F53 (pausing is level-crossing)
    "A. Lechowicz, N. Christianson, J. Zuo, N. Bashir, M. Hajiesmaili, A. Wierman, P. Shenoy. The Online Pause and Resume Problem: Optimal Algorithms and An Application to Carbon-Aware Load Shifting. Proc. ACM Meas. Anal. Comput. Syst. (SIGMETRICS) 7(3), 2023.",
    "S. O. Rice. Mathematical Analysis of Random Noise. Bell System Technical Journal 23(3), 282-332, 1944.",
    # F55 (beyond a day, slack buys a prophet's saving)
    "L. Moser. On a Problem of Cayley. Scripta Mathematica 22, 289-292, 1956.",
    "D. Slepian. The One-Sided Barrier Problem for Gaussian Noise. Bell System Technical Journal 41(2), 463-501, 1962.",
    "U. Krengel, L. Sucheston. Semiamarts and Finite Values. Bulletin of the American Mathematical Society 83(4), 745-747, 1977.",
    "M. R. Leadbetter, G. Lindgren, H. Rootzen. Extremes and Related Properties of Random Sequences and Processes. Springer, 1983.",
    # F57 (flexibility in the wrong unit: absolute slack vs slowdown)
    "M. Jeon, S. Venkataraman, A. Phanishayee, J. Qian, W. Xiao, F. Yang. Analysis of Large-Scale Multi-Tenant GPU Clusters for DNN Training Workloads. USENIX ATC, 947-960, 2019.",
    "A. Wierman, M. Harchol-Balter. Classifying Scheduling Policies with Respect to Unfairness in an M/GI/1. ACM SIGMETRICS, 238-249, 2003.",
    "R. T. Rockafellar, S. Uryasev. Optimization of Conditional Value-at-Risk. Journal of Risk 2(3), 21-41, 2000.",
    "W. A. Hanafy, Q. Liang, N. Bashir, D. Irwin, P. Shenoy. CarbonScaler: Leveraging Cloud Workload Elasticity for Optimizing Carbon-Efficiency. Proc. ACM Meas. Anal. Comput. Syst. (SIGMETRICS) 7(3), 2023.",
    # F56 (signal forensics: imputed hourly signals)
    "Electricity Maps. Methodology: Electricity Mix and Derived Signals. Electricity Maps white paper, 2025.",
    # F54 (edges and plateaus: ramps of carbon-aware load)
    "North American Electric Reliability Corporation. Characteristics and Risks of Emerging Large Loads. NERC Large Loads Task Force white paper, 2025.",
    "North American Electric Reliability Corporation. Level 2 Alert: Large Load Interconnection, Study, Commissioning, and Operations. NERC alert, 2025.",
    "ENTSO-E (European Network of Transmission System Operators for Electricity). Report on Deterministic Frequency Deviations. ENTSO-E report, 2019.",
    "J. Kruse, B. Schafer, D. Witthaut. Exploring Deterministic Frequency Deviations with Explainable AI. IEEE SmartGridComm, 2021.",
    # F62 (the discount is the emission: flexibility rewards and rebound)
    "W. S. Jevons. The Coal Question. Macmillan, London, 1865.",
    "J. D. Khazzoom. Economic Implications of Mandated Efficiency in Standards for Household Appliances. The Energy Journal 1(4), 21-40, 1980.",
    "H. D. Saunders. The Khazzoom-Brookes Postulate and Neoclassical Growth. The Energy Journal 13(4), 131-148, 1992.",
    "K. Gillingham, D. Rapson, G. Wagner. The Rebound Effect and Energy Efficiency Policy. Review of Environmental Economics and Policy 10(1), 68-88, 2016.",
    "A. S. Luccioni, E. Strubell, K. Crawford. From Efficiency Gains to Rebound Effects: The Problem of Jevons' Paradox in AI's Polarized Environmental Debate. ACM FAccT, 2025.",
    "M. Demirer, A. Fradkin, N. Tadelis, S. Peng. The Emerging Market for Intelligence: Pricing, Supply, and Demand for LLMs. NBER Working Paper 34608, 2025.",
    # F34 (price of a shifted tonne)
    "U.S. Environmental Protection Agency. Report on the Social Cost of Greenhouse Gases: Estimates Incorporating Recent Scientific Advances. EPA report, 2023.",
    "Bloomberg New Energy Finance. Energy Storage Systems Cost Survey 2025. BNEF report, 2025.",
    "Turner & Townsend. Data Centre Construction Cost Index 2025-2026. Industry report, 2025.",
    "J. Lindberg, Y. Abdennadher, J. Chen, B. C. Lesieutre, L. Roald. A Guide to Reducing Carbon Emissions through Data Center Geographical Load Shifting. ACM e-Energy, 2021.",
    # F35 (who produced the saving)
    "L. Han, J. Kakadia, B. C. Lee, U. Gupta. Fair-CO2: Fair Attribution for Cloud Carbon Emissions. ISCA, 646-663, 2025.",
    "D. Maji, N. Bashir, D. Irwin, P. Shenoy, R. K. Sitaraman. The Green Mirage: Impact of Location- and Market-based Carbon Intensity Estimation on Carbon Optimization Efficacy. ACM e-Energy, 2024.",
    "P. H. Wicksteed. An Essay on the Co-ordination of the Laws of Distribution. Macmillan, 1894.",
    "R. J. Aumann, L. S. Shapley. Values of Non-Atomic Games. Princeton University Press, 1974.",
    # F36 (which signal? the correlation law)
    "J. A. de Chalendar, J. Taggart, S. M. Benson. Tracking Emissions in the US Electricity System. Proceedings of the National Academy of Sciences 116(51), 25497-25502, 2019.",
    "J. D. C. Little. A Proof for the Queuing Formula L = lambda W (Little's law). Operations Research 9(3), 383-387, 1961.",
    "W. A. Hanafy, Q. Liang, N. Bashir, D. Irwin, P. Shenoy. Going Green for Less Green: Optimizing the Cost of Reducing Cloud Carbon Emissions. ASPLOS, 2024.",
    # F38 (the carbon signal is an ordering)
    "J. Edmonds. Submodular Functions, Matroids, and Certain Polyhedra. Combinatorial Structures and Their Applications, 69-87, 1970.",
    "N. V. Shakhlevich, V. A. Strusevich. Pre-emptive Scheduling Problems with Controllable Processing Times. Journal of Scheduling 8(3), 233-253, 2005.",
    "M. Joseph, T. Savadi, A. Souza. LiteCast: A Lightweight Forecaster for Carbon Optimizations. arXiv:2511.06187, 2025.",
    # F40 (the counterfactual battery: storage investment responds)
    "C. R. Knittel, J. R. L. Senga, S. Wang. Flexible Data Centers and the Grid: Lower Costs, Higher Emissions? NBER Working Paper 34065, 2025.",
    "P. Gagnon, W. Cole. Planning for the Evolution of the Electric Grid with a Long-Run Marginal Emission Rate. iScience 25(3), 103915, 2022.",
    # F39 (forecast quality is not forecast value)
    "A. H. Murphy. What Is a Good Forecast? An Essay on the Nature of Goodness in Weather Forecasting. Weather and Forecasting 8(2), 281-293, 1993.",
    "A. N. Elmachtoub, P. Grigas. Smart Predict-then-Optimize. Management Science 68(1), 9-26, 2022.",
    "D. Maji, P. Shenoy, R. K. Sitaraman. CarbonCast: Multi-Day Forecasting of Grid Carbon Intensity. ACM BuildSys, 2022.",
    "J. E. Smith, R. L. Winkler. The Optimizer's Curse: Skepticism and Postdecision Surprise in Decision Analysis. Management Science 52(3), 311-322, 2006.",
    # F41 (coarse signals tame the herd)
    "S. Gottwalt, W. Ketter, C. Block, J. Collins, C. Weinhardt. Demand Side Management: A Simulation of Household Behavior under Variable Prices. Energy Policy 39(12), 8163-8174, 2011.",
    "R. Sioshansi. Modeling the Impacts of Electricity Tariffs on Plug-In Hybrid Electric Vehicle Charging, Costs, and Emissions. Energy Policy 48, 671-680, 2012.",
    # F43 (accounting decides the herd)
    "D. Monderer, L. S. Shapley. Potential Games. Games and Economic Behavior 14(1), 124-143, 1996.",
    "W. H. Sandholm. Potential Games with Continuous Player Sets. Journal of Economic Theory 97(1), 81-108, 2001.",
    "S. P. Holland, E. T. Mansur. Is Real-Time Pricing Green? The Environmental Impacts of Electricity Demand Variance. Review of Economics and Statistics 90(3), 550-561, 2008.",
    "R. E. Lucas. Econometric Policy Evaluation: A Critique. Carnegie-Rochester Conference Series on Public Policy 1, 19-46, 1976.",
    "C. A. E. Goodhart. Problems of Monetary Management: The U.K. Experience. Papers in Monetary Economics, Reserve Bank of Australia, 1975.",
    "J. C. Perdomo, T. Zrnic, C. Mendler-Dunner, M. Hardt. Performative Prediction. International Conference on Machine Learning (ICML), PMLR 119, 7599-7609, 2020.",
    # F45 (a rate is a subsidy)
    "G. E. Helfand. Standards versus Standards: The Effects of Different Pollution Restrictions. American Economic Review 81(3), 622-634, 1991.",
    "S. P. Holland, J. E. Hughes, C. R. Knittel. Greenhouse Gas Reductions under Low Carbon Fuel Standards? American Economic Journal: Economic Policy 1(1), 106-146, 2009.",
    "W. Dinkelbach. On Nonlinear Fractional Programming. Management Science 13(7), 492-498, 1967.",
    "A. Charnes, W. W. Cooper. Programming with Linear Fractional Functionals. Naval Research Logistics Quarterly 9(3-4), 181-186, 1962.",
    "Green Software Foundation. Software Carbon Intensity (SCI) Specification. ISO/IEC 21031:2024, 2024.",
    # F46 (the clean hours are taken)
    "F. C. Schweppe, M. C. Caramanis, R. D. Tabors, R. E. Bohn. Spot Pricing of Electricity. Kluwer Academic Publishers, 1988.",
    # F47 (nervous schedulers: re-planning on forecast revisions)
    "D. C. Steele. The Nervous MRP System: How to Do Battle. Production and Inventory Management 16(4), 83-89, 1975.",
    "J. D. Blackburn, D. H. Kropp, R. A. Millen. A Comparison of Strategies to Dampen Nervousness in MRP Systems. Management Science 32(4), 413-429, 1986.",
    "E. Genov, J. Ruddick, C. Bergmeir, M. Vafaeipour, T. Coosemans, S. Garcia, M. Messagie. Balancing Forecast Accuracy and Switching Costs in Online Optimization of Energy Management Systems. arXiv:2407.03368, 2025.",
    # F48 (one kW, two products: event vs habit)
    # F49 (crowd-in: solar value deflation and its reversal by flexible demand)
    "L. Hirth. The Market Value of Variable Renewables: The Effect of Solar Wind Power Variability on their Relative Price. Energy Economics 38, 218-236, 2013.",
    "A. D. Mills, R. H. Wiser. Changes in the Economic Value of Photovoltaic Generation at High Penetration Levels: A Pilot Case Study of California. IEEE Journal of Photovoltaics 3(4), 1394-1402, 2013.",
    "T. H. Norris, T. Profeta, D. Patino-Echeverri, A. Cowie-Haskell. Rethinking Load Growth: Assessing the Potential for Integration of Large Flexible Loads in US Power Systems. Nicholas Institute for Energy, Environment & Sustainability, Duke University, Report NI R 25-01, 2025.",
    # F50 (verification: switchback trials of a carbon-aware fleet)
    "I. Bojinov, D. Simchi-Levi, J. Zhao. Design and Analysis of Switchback Experiments. Management Science 69(7), 3759-3777, 2023.",
    "W. Jiang, O. Huber, M. C. Ferris, L. Roald. Can Carbon-Aware Electric Load Shifting Reduce Emissions? An Equilibrium-Based Analysis. arXiv:2504.07248, 2025.",
    "M. Fowlie, C. Wolfram, P. Baylis, C. A. Spurlock, A. Todd-Blick, P. Cappers. Default Effects and Follow-On Behaviour: Evidence from an Electricity Pricing Program. Review of Economic Studies 88(6), 2886-2934, 2021.",
    # F51 (the bill sets the cap: demand charges)
    "H. Xu, B. Li. Reducing Electricity Demand Charge for Data Centers with Partial Execution. ACM e-Energy, 2014.",
    "J. McLaren, S. Mullendore, N. Laws, K. Anderson. Identifying Potential Markets for Behind-the-Meter Battery Energy Storage: A Survey of U.S. Demand Charges. NREL Technical Report NREL/TP-6A20-68963, 2017.",
    "Z. Liu, A. Wierman, Y. Chen, B. Razon, N. Chen. Data Center Demand Response: Avoiding the Coincident Peak via Workload Shifting and Local Generation. ACM SIGMETRICS, 2013.",
    "Bundesnetzagentur. Festlegungsverfahren zur Allgemeinen Netzentgeltsystematik Strom (AgNes), Beschlusskammer 4. Bundesnetzagentur, 2025.",
    # F52 (slack cuts work: coalescing superseding work)
    "H. M. Wagner, T. M. Whitin. Dynamic Version of the Economic Lot Size Model. Management Science 5(1), 89-96, 1958.",
    "N. Absi, S. Dauzere-Peres, S. Kedad-Sidhoum, B. Penz, C. Rapine. Lot Sizing with Carbon Emission Constraints. European Journal of Operational Research 227(1), 55-61, 2013.",
    "H. Classen, J. Thierfeldt, J. Tochman-Szewc, P. Wiesner, O. Kao. Carbon-Awareness in CI/CD. ICSOC 2023 Workshops, LNCS, Springer, 2024.",
    "A. Najafi, P. C. Rigby, W. Shang. Bisecting Commits and Modeling Commit Risk During Testing. ACM ESEC/FSE, 2019.",
]

CONFERENCES = ("EuroSys", "e-Energy", "ASPLOS", "Middleware", "BuildSys", "SIGMETRICS", "FOCS", "HotCarbon",
               "HPCA", "SoCC", "Cluster", "ISCA", "NSDI", "OSDI", "SOSP")


def entry_type(venue: str) -> tuple[str, str]:
    """(BibTeX type, field) for a venue string: conference -> inproceedings, journal -> article, else misc."""
    head = re.sub(r",?\s*(?:18|19|20)\d\d.*$", "", venue).strip()
    if any(c in head for c in CONFERENCES):
        return "inproceedings", "booktitle"
    if re.search(r"\d+\(\d+\)|\b\d+, \d", venue) and not re.search(r"Working Paper|Communication|White paper", venue):
        return "article", "journal"
    return "misc", "howpublished"


def read_refs(path: Path) -> list[str]:
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "REFS" for t in node.targets):
            return list(ast.literal_eval(node.value))
    return []


def parse(ref: str) -> dict:
    parts = [p.strip() for p in re.split(r"(?:(?<=[a-z0-9\)\]'])|(?<=/CD)|(?<= AI))\.\s+(?=[A-Z0-9\"'])", ref.strip()) if p.strip()]
    authors = parts[0] if parts else ref
    title = parts[1] if len(parts) > 1 else ""
    rest = ". ".join(parts[2:]).rstrip(".")
    years = re.findall(r"(?:18|19|20)\d\d", ref)
    year = years[-1] if years else ""
    return {"authors": authors, "title": title.rstrip("."), "venue": rest, "year": year}


def bib_authors(a: str) -> str:
    a = re.sub(r",?\s+et al\.?", " and others", a)
    names = [n.strip() for n in re.split(r",\s*|\s+&\s+|\s+and\s+(?!others)", a) if n.strip()]
    return " and ".join(names)


def key(e: dict) -> str:
    first = re.split(r",|\s+and\s+|&", re.sub(r",?\s+et al\.?", "", e["authors"]))[0].strip()
    surname = re.sub(r"[^A-Za-z]", "", first.split()[-1]) if first else "anon"
    word = re.sub(r"[^A-Za-z]", "", (e["title"].split() or ["x"])[0]).lower()
    return f"{surname.lower()}{e['year']}{word}"


def esc(s: str) -> str:
    return s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")


def main() -> None:
    seen, entries = set(), []
    refs = [r for src in SOURCES for r in read_refs(src)] + EXTRA
    for r in refs:
        if "Workshop draft" in r:  # unpublished self-citations break anonymity
            continue
        e = parse(r)
        if not e["title"]:  # unparseable: keep the whole string as the title
            e = {"authors": "", "title": r.rstrip("."), "venue": "", "year": e["year"]}
        t = e["title"].lower()
        if t in seen:
            continue
        seen.add(t)
        e["key"] = key(e)
        entries.append(e)
    keys = {}
    for e in entries:  # make keys unique
        k = e["key"]
        keys[k] = keys.get(k, 0) + 1
        if keys[k] > 1:
            e["key"] = f"{k}{chr(ord('a') + keys[k] - 1)}"
    lines = ["% Generated by scripts/build_bib.py from the REFS lists in scripts/build_workshop*.py.",
             "% Conference and journal entries are typed from their venue strings; check them against the",
             "% publishers' records (and add DOIs) before submission.", ""]
    for e in entries:
        kind, field = entry_type(e["venue"])
        venue = e["venue"]
        if kind != "misc":  # the year has its own field
            venue = re.sub(r",?\s*(?:19|20)\d\d\s*$", "", re.sub(r"^(?:ACM|IEEE)\s+(?=e-Energy|SoCC|Cluster)", "", venue)).strip()
        lines += [f"@{kind}{{{e['key']},",
                  f"  author = {{{esc(bib_authors(e['authors']))}}},",
                  f"  title = {{{{{esc(e['title'])}}}}},",
                  f"  {field} = {{{esc(venue)}}},",
                  f"  year = {{{e['year']}}},", "}", ""]
    hand = OUT.parent / "refs_hand.bib"   # hand-written entries, appended verbatim
    if hand.exists():
        have = {e["key"] for e in entries}
        for block in re.split(r"\n(?=@)", hand.read_text()):
            m = re.match(r"\s*@\w+\{([^,]+),", block)
            if m and m.group(1) not in have:
                lines += [block.strip(), ""]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines))
    print(f"{len(entries)} entries -> {OUT.relative_to(ROOT)}")
    for e in entries:
        print(f"  {e['key']}: {e['title'][:70]}")


if __name__ == "__main__":
    main()
