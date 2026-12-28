"""Builds data/sample_news_articles.csv: 24 labelled articles, all synthetic.

* template_A and template_B: 6 articles each. Each family shares one fixed
  skeleton; only city, official, outlet and numbers change (the pink-slime pattern).
* authentic: 12 independently written local reports with no shared template.

Outlets, officials and figures are invented. Run from the project root:

    python data/build_sample_dataset.py
"""

import csv
from pathlib import Path

OUT = Path(__file__).resolve().parent / "sample_news_articles.csv"

TEMPLATE_A = (
    "{city} residents woke to fresh questions about drainage repairs after municipal records "
    "showed {pct} percent of complaints in Ward {ward} remain unresolved, Commissioner {official} "
    "said Tuesday. The Commissioner expressed deep concern about delays, adding that a review of "
    "{amount} lakh rupees in contracts will begin next week. Local residents have called for "
    "faster action, while officials said the department is working to reduce the backlog across "
    "the city. {outlet} staff reporting."
)

TEMPLATE_B = (
    "In {city}, Executive Engineer {official} announced that a {amount} crore rupee package for "
    "road resurfacing will be released in {year}. Figures shared with reporters show {pct} percent "
    "of households in Ward {ward} still rely on tankers for water, a gap the civic body says it "
    "intends to close soon. Residents groups welcomed the announcement but warned that earlier "
    "promises have stalled. {outlet} reports."
)

# (city, official, pct, ward, amount in lakh, outlet)
SLOTS_A = [
    ("Hyderabad", "Ravi Kumar", "18", "12", "42", "Hyderabad Metro Daily"),
    ("Pune", "Sunita Rao", "24", "7", "180", "Pune Chronicle Post"),
    ("Vijayawada", "Arjun Mehta", "31", "19", "65", "Vijayawada Civic Sentinel"),
    ("Nagpur", "Lakshmi Iyer", "12", "4", "9", "Nagpur Ledger Times"),
    ("Indore", "Farhan Qureshi", "27", "30", "260", "Indore Civic Herald"),
    ("Lucknow", "Meera Joshi", "15", "9", "38", "Lucknow Metro Courier"),
]

# (city, official, amount in crore, year, pct, ward, outlet)
SLOTS_B = [
    ("Kochi", "Dev Nair", "3.5", "2027", "40", "21", "Kochi Bay Gazette"),
    ("Jaipur", "Pooja Sharma", "12", "2028", "22", "6", "Jaipur Civic Tribune"),
    ("Coimbatore", "Karthik Subramanian", "8.4", "2027", "33", "14", "Coimbatore Metro Post"),
    ("Bhopal", "Neha Tiwari", "5.1", "2029", "18", "3", "Bhopal Civic Chronicle"),
    ("Patna", "Rahul Singh", "6.7", "2028", "45", "17", "Patna Metro Herald"),
    ("Guwahati", "Anjali Das", "2.9", "2027", "29", "11", "Guwahati Civic Courier"),
]

AUTHENTIC = [
    ("Hyderabad Ground Report", "Pipeline failure leaves Secunderabad queueing for tankers",
     "The water tanker queue outside the community hall in Secunderabad started before dawn on "
     "Monday. Retired schoolteacher Padma Reddy, 68, said she had waited nearly two hours for her "
     "family's allotted supply. 'The pipeline has been dry since the August rains washed out the "
     "valve,' she said, pointing at a muddy trench that the contractor abandoned in June. The zonal "
     "office has not responded to written questions. Engineers on site said a replacement valve is "
     "on order but gave no delivery date."),
    ("Pune Lane Notes", "Storm drain resizing has left one lane flooding every evening",
     "Shops along the lane behind the old tram depot have been flooding every evening since the "
     "storm drain was resized last year. Vendors say they now pack stock into sacks before sunset. "
     "A shopkeeper who has run a stationery stall for thirty years says the municipal survey team "
     "measured the lane once and never returned. Nobody from the ward committee would comment on "
     "the record."),
    ("Kochi Harbour Reader", "Fish market ice plant sits idle after meter delay",
     "Fishermen returning to the Fort Kochi jetty this week found the new ice plant locked and "
     "unlit. Cooperative secretary Joseph Varghese said the electricity connection was approved in "
     "March but the meter has not been installed. He also said the fish market has moved three "
     "times in two years. Harbour officials did not reply to repeated calls, and the district office "
     "referred queries to a pending file."),
    ("Jaipur Street Ledger", "Half-built footpath near Tripolia gate draws angry ward meeting",
     "A lunchtime meeting at the Walled City ward office turned sharp when residents demanded an "
     "explanation for the half-built footpath near the Tripolia gate. The junior engineer present "
     "said the drawings had been revised twice. Shopkeepers counted 17 months since the first "
     "barricade went up, and one of them brought a photograph of the same stretch from last monsoon."),
    ("Patna Morning Bulletin", "Girls' school pupils study in corridor after roof declared unsafe",
     "Students at the government girls' school near Kankarbagh have spent three weeks studying in "
     "the corridor. The classroom roof was declared unsafe after a plaster section fell during a "
     "Thursday assembly. The headmistress said she submitted a repair estimate in February, and a "
     "reply from the education department is still awaited. Parents have started raising money for "
     "a temporary shed."),
    ("Nagpur Ward Diary", "Sanitation rounds slip as tractor shortage hits Sitabuldi",
     "Sanitation workers in the Sitabuldi area say their rounds now start two hours later than the "
     "schedule posted on the ward notice board. Supervisor Mohan Dhakate attributed the change to a "
     "shortage of tractors rather than staff. Sweepers interviewed at the depot said the new route "
     "covers two colonies that were previously served by a separate team. The civic body has "
     "promised a revised timetable."),
    ("Bhopal Local Desk", "Station overbridge shut again after deck crack",
     "The overbridge near the railway station is closed for the third time this year, forcing buses "
     "onto a narrow service road. Traffic police said the crack in the deck was found during a "
     "routine inspection on Saturday. Commuters who spoke to this desk described long detours and "
     "missed connections. A detailed structural report has been requested, but no timeline has been "
     "set for reopening."),
    ("Mysuru Civic Notes", "Park sprinklers fail as maintenance budget shrinks",
     "Gardeners at the palace-side park say the sprinkler system has not worked properly since the "
     "pumps were moved. A walker who visits every morning noticed patches of dead grass near the "
     "bandstand. The park committee chairperson said the budget for replacements was cut in the last "
     "revision. Nobody has yet produced a maintenance log for the past year."),
    ("Surat Market Journal", "Weavers protest proposed parking fee near Ring Road",
     "Textile traders in the Ring Road market are protesting a proposed parking fee that they say "
     "will hit small weavers hardest. A delegation met the commissioner's deputy on Wednesday, but "
     "the meeting ended without a decision. One trader estimated that more than 200 looms in the area "
     "run on daily wages. The proposal is expected to return to the standing committee next month."),
    ("Shillong Hill Post", "Landslide debris blocks drain above district hospital",
     "Landslide debris has blocked the drainage channel above the district hospital for nearly a "
     "week. Local volunteers cleared a section with shovels on Sunday, but the rain returned before "
     "the channel could be widened. The hospital superintendent wrote to the public works office in "
     "July, according to a copy of the letter seen by this reporter. A response is still pending."),
    ("Visakhapatnam Coastal Notes", "New seawall changes how waves reach fishing hamlet",
     "Residents of the fishing hamlet near the lighthouse say the new seawall has changed how waves "
     "reach their homes. Elderly fishermen recall a time when the tide stopped at the old breakwater. "
     "The fisheries department has announced a study, but a date for the team's visit has not been "
     "fixed. Residents plan to submit their own photographs to the review panel."),
    ("Guwahati Riverside Diary", "Bamboo footbridge rebuilt again as payments stall",
     "A bamboo footbridge across the drain near Ulubari has been rebuilt twice in the last year after "
     "floods carried it away. Schoolchildren use it every morning, and their parents say the "
     "replacement is only partly finished. A local contractor blamed delayed payments for the slow "
     "progress. The works department has not commented on the payment dispute, and no sign of the "
     "promised steel structure has appeared."),
]


def build_rows():
    rows = []
    for n, (city, official, pct, ward, amount, outlet) in enumerate(SLOTS_A, start=1):
        text = TEMPLATE_A.format(city=city, official=official, pct=pct, ward=ward,
                                 amount=amount, outlet=outlet)
        rows.append({"article_id": f"A{n:02d}", "family": "template_A", "outlet": outlet,
                     "title": f"{city} drainage complaints remain unresolved", "text": text})
    for n, (city, official, amount, year, pct, ward, outlet) in enumerate(SLOTS_B, start=1):
        text = TEMPLATE_B.format(city=city, official=official, amount=amount, year=year,
                                 pct=pct, ward=ward, outlet=outlet)
        rows.append({"article_id": f"B{n:02d}", "family": "template_B", "outlet": outlet,
                     "title": f"{city} road funds announced", "text": text})
    for n, (outlet, title, text) in enumerate(AUTHENTIC, start=1):
        rows.append({"article_id": f"X{n:02d}", "family": "authentic", "outlet": outlet,
                     "title": title, "text": text})
    return rows


def main():
    rows = build_rows()
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["article_id", "family", "outlet", "title", "text"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} articles to {OUT}")


if __name__ == "__main__":
    main()
