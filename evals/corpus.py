"""Source texts for the synthetic eval documents.

Each document is written here, so the exact text inside every generated PDF is known
and extraction/OCR quality can be measured against it. Key points are lists of
substrings (lower-case) that must ALL appear in a summary for the point to count.
All organisations, people and figures are fictional.
"""

DOCUMENTS = {
    "bikeshare_report": {
        "language": "en",
        "title": "Riverton Bike Share: 2024 Annual Report",
        "body": """Riverton Bike Share launched in March 2023 with 60 stations. By the end of 2024 the network had grown to 120 stations and 1,500 bicycles, including 500 electric bikes.

Riders made 410,000 trips in 2024, almost double the 215,000 trips recorded in 2023. The average trip lasted 14 minutes. Electric bikes accounted for 35 percent of all trips even though they make up only a third of the fleet, which shows strong demand for assisted riding on the city's hills.

Membership grew to 18,200 annual members. Low-income residents can join for 5 dollars a year through the Access Pass programme, and 2,900 people used that option in 2024. Surveys show that 41 percent of members use the service to commute to work or school.

Total revenue reached 2.1 million dollars, covering 78 percent of operating costs. The remaining costs were funded by the city transport department and a sponsorship agreement with Harbor Credit Union.

Safety remained a priority. The free helmet programme handed out 3,400 helmets, and reported incidents fell by 18 percent compared with 2023 despite the higher number of trips.

For 2025, the operator plans to add 30 stations in the eastern districts, which currently have no coverage, and to replace 200 older bicycles. A new mobile app with real-time dock availability will launch in the spring.""",
        "key_points": [["120", "station"], ["410,000"], ["electric"], ["2025"]],
    },
    "clinic_memo": {
        "language": "en",
        "title": "Memo: New Appointment System at Northside Health Clinic",
        "body": """To all staff at Northside Health Clinic. From 1 September, the clinic will replace its telephone-only booking process with an online appointment system that patients can use at any time of day.

The change responds to long waiting times. In the last quarter patients waited an average of 23 days for a routine appointment, and the phone line was busy for more than half of all calls during the morning peak. Our target is to reduce the average wait to 10 days by the end of the year.

Patients will still be able to book by phone. The phone line will stay open from 8 am to 6 pm on weekdays, and reception staff will help patients who do not use the internet. Same-day urgent appointments will continue to be handled by phone only.

All reception and nursing staff must attend one of two training sessions, on 20 August or 27 August, from 2 pm to 4 pm in Meeting Room B. The sessions will cover the booking screens, cancellations and how to handle double bookings.

The new system stores patient data on servers located in the country and meets national health privacy rules. Staff must never share login details. Please send questions to the practice manager, Dana Whitfield, before 15 August.""",
        "key_points": [["online"], ["1 september"], ["23 days"], ["training"]],
    },
    "sleep_study": {
        "language": "en",
        "title": "Sleep Duration and Exam Performance in University Students",
        "body": """This study examined whether the amount of sleep students get in the weeks before exams is linked to their exam results. We followed 312 undergraduate students at a large public university for eight weeks during the spring semester.

Participants wore wrist-based activity trackers that recorded sleep duration every night, and they completed a short daily survey about caffeine use and study hours. Exam grades were collected from university records with the students' consent.

Students who slept at least seven hours per night on average scored 9 percent higher on their final exams than students who slept less than six hours. The difference remained after adjusting for study hours, prior grades and caffeine intake. Irregular sleep schedules, with bedtimes varying by more than two hours, were also linked to lower grades.

Caffeine use rose sharply in the final two weeks before exams, and students who drank more than three caffeinated drinks per day slept 40 minutes less on average.

The study has limitations. It was observational, so it cannot prove that sleep causes better grades, and the sample came from a single university. We recommend that universities include sleep education in student well-being programmes and avoid scheduling exams before 9 am.""",
        "key_points": [["312"], ["seven hours"], ["9 percent"], ["caffeine"]],
    },
    "refund_policy": {
        "language": "en",
        "title": "Bluefern Books Returns and Refund Policy",
        "body": """Bluefern Books wants every customer to be happy with their order. If you are not satisfied, you may return most items within 30 days of delivery.

Printed books and gifts can be returned for a full refund if they are unused and in their original condition. Items that arrive damaged or are not what you ordered will be replaced or refunded at no cost to you, including the return shipping.

E-books and audiobooks cannot be refunded once they have been downloaded or streamed. Gift cards are not refundable.

To start a return, sign in to your account, open the order and choose Return an item. You will receive a prepaid return label by email. For returns that are not caused by our error, a return shipping fee of 4.95 dollars is deducted from the refund.

Refunds are processed within 5 to 7 business days after the returned item reaches our warehouse. The money goes back to the original payment method. Your bank may take a few additional days to show the credit.""",
        "key_points": [["30 days"], ["e-book"], ["refund"]],
    },
    "bibliotheque_fr": {
        "language": "fr",
        "title": "La bibliotheque municipale de Valmont rouvre ses portes",
        "body": """Apres dix-huit mois de travaux, la bibliotheque municipale de Valmont rouvrira ses portes le 4 mars. La renovation a coute 3,2 millions d'euros, finances en grande partie par la region.

Le batiment dispose desormais d'un espace numerique avec quarante ordinateurs, d'une salle de lecture pour les enfants et d'une terrasse ouverte au public pendant l'ete. Les horaires d'ouverture sont elargis : la bibliotheque sera ouverte six jours sur sept, de 9 heures a 19 heures.

L'inscription reste gratuite pour tous les habitants de la commune. Les usagers pourront emprunter jusqu'a dix documents pendant quatre semaines. Un service de portage de livres a domicile sera propose aux personnes agees.

La maire a declare que la bibliotheque doit devenir un lieu de rencontre pour toutes les generations.""",
        "key_points": [["librar"], ["march"]],
    },
    "notice_de": {
        "language": "de",
        "title": "Hinweis: Wartungsarbeiten am Wasserwerk",
        "body": """Wegen dringender Wartungsarbeiten am Wasserwerk Nord wird die Wasserversorgung in der Altstadt am Dienstag, dem 12. Mai, zwischen 8 und 14 Uhr unterbrochen.

Die Stadtwerke bitten alle Anwohner, rechtzeitig Trinkwasser vorzuraten. An der Marktstrasse wird ein Wasserwagen bereitstehen. Nach dem Ende der Arbeiten kann das Wasser fuer kurze Zeit truebe sein. In diesem Fall sollte man den Hahn einige Minuten laufen lassen.

Bei Fragen erreichen Sie den Kundenservice der Stadtwerke telefonisch von Montag bis Freitag.""",
        "key_points": [["water"]],
    },
}
