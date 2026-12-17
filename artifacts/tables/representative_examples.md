# Representative MuSiQue examples

Gold answers are shown here for inspection. They are not passed to normal inference.

## `2hop__135584_34638` (date)

Question: When did the person who the Julian calendar is named for die?

Annotated final answer: March 44 BC

- Hop 1: raw `The Julian calendar was named for whom?` → rendered `The Julian calendar was named for whom?` → annotated answer `Julius Caesar` (support idx 10, answer is a token span: True).
- Hop 2: raw `When did #1 die?` → rendered `When did #1 die?` → annotated answer `March 44 BC` (support idx 5, answer is a token span: True).

Supporting paragraph 5, title: Roman Republic

Caesar was now the primary figure of the Roman state, enforcing and entrenching his powers. His enemies feared that he had ambitions to become an autocratic ruler. Arguing that the Roman Republic was in danger, a group of senators hatched a conspiracy and assassinated Caesar at a meeting of the Senate in March 44 BC.  Mark Antony, Caesar's lieutenant, condemned Caesar's assassination, and war broke out between the two factions. Antony was denounced as a public enemy, and Caesar's adopted son and chosen heir, Gaius Octavianus, was entrusted with the command of the war against him. At the Battle of Mutina Mark Antony was defeated by the consuls Hirtius and Pansa, who were both killed.

Supporting paragraph 10, title: Julian calendar

The Julian calendar, proposed by Julius Caesar in 708 AUC (46 BC/BCE), was a reform of the Roman calendar. It took effect on 1 January 709 AUC (45 BC/BCE), by edict. It was the predominant calendar in the Roman world, most of Europe, and in European settlements in the Americas and elsewhere, until it was gradually replaced by the Gregorian calendar, promulgated in 1582 by Pope Gregory XIII.

One distractor, title: Battle of Lemo

The Battle of Lemo was fought during the Finnish War between Sweden and Russia on 19–20 June 1808 (Julian calendar 7–8 June).

## `2hop__621128_7606` (number)

Question: How many students attended the alma mater of Hal Patterson across all campuses in the fall of 2014?

Annotated final answer: 26,968

- Hop 1: raw `Hal Patterson >> educated at` → rendered `For "Hal Patterson", identify the following: educated at.` → annotated answer `University of Kansas` (support idx 19, answer is a token span: True).
- Hop 2: raw `How many students attended #1 combined in fall of 2014?` → rendered `How many students attended #1 combined in fall of 2014?` → annotated answer `26,968` (support idx 7, answer is a token span: True).

Supporting paragraph 7, title: University of Kansas

Enrollment at the Lawrence and Edwards campuses was 23,597 students in fall 2014; an additional 3,371 students were enrolled at the KU Medical Center for a total enrollment of 26,968 students across the three campuses. The university overall employed 2,663 faculty members in fall 2012.

Supporting paragraph 19, title: Hal Patterson

Harold "Prince Hal" Edward Patterson (October 4, 1932November 21, 2011) was a star American college basketball player at the University of Kansas, and a professional Canadian football player with the Canadian Football League Montreal Alouettes and Hamilton Tiger-Cats. Patterson is a member of the Canadian Football Hall of Fame, and in 2006, was voted one of the CFL's Top 50 players (#13) of the league's modern era by Canadian sports network TSN.

One distractor, title: Falls High School

Falls High School is a public high school located in International Falls, Minnesota. The school's class ring design is the oldest class ring tradition in the United States, dating back to 1929. As of 2014 approximately 600 students attend classes in the school. Every grade level ranges from 70-100 students. In the Fall of 2014 the school changed policies and changed over from a 6 period day to a 7 period day. The students have 5 minutes between each class to maneuver to the next one.

## `2hop__100331_85374` (other)

Question: What is the southern tip of the continent where Togo is located named?

Annotated final answer: Cape Agulhas

- Hop 1: raw `The continent that Togo is on is what?` → rendered `The continent that Togo is on is what?` → annotated answer `Africa` (support idx 10, answer is a token span: True).
- Hop 2: raw `what is the name of the southern tip of #1` → rendered `what is the name of the southern tip of #1` → annotated answer `Cape Agulhas` (support idx 11, answer is a token span: True).

Supporting paragraph 10, title: Togo

Togo (), officially the Togolese Republic (), is a country in West Africa bordered by Ghana to the west, Benin to the east and Burkina Faso to the north. The sovereign state extends south to the Gulf of Guinea, where its capital Lomé is located. Togo covers , making it one of the smallest countries in Africa, with a population of approximately /1e6 round 1 million.

Supporting paragraph 11, title: Cape of Good Hope

A common misconception is that the Cape of Good Hope is the southern tip of Africa. This misconception was based on the misbelief that the Cape was the dividing point between the Atlantic and Indian Oceans. Contemporary geographic knowledge instead states the southernmost point of Africa is Cape Agulhas about 150 kilometres (90 mi) to the east - southeast. The currents of the two oceans meet at the point where the warm - water Agulhas current meets the cold water Benguela current and turns back on itself. That oceanic meeting point fluctuates between Cape Agulhas and Cape Point (about 1.2 kilometres (0.75 mi) east of the Cape of Good Hope).

One distractor, title: New Amsterdam

New Amsterdam (Dutch: Nieuw Amsterdam) was a 17th - century Dutch settlement established at the southern tip of Manhattan Island that served as the seat of the colonial government in New Netherland. The factorij became a settlement outside Fort Amsterdam. The fort was situated on the strategic southern tip of the island of Manhattan and was meant to defend the fur trade operations of the Dutch West India Company in the North River (Hudson River). In 1624, it became a provincial extension of the Dutch Republic and was designated as the capital of the province in 1625.

## `2hop__366769_65151` (year)

Question: When was the country of which Kristina Lennox-Silva is a national declared a US territory?

Annotated final answer: 1898

- Hop 1: raw `Kristina Lennox-Silva >> country of citizenship` → rendered `For "Kristina Lennox-Silva", identify the following: country of citizenship.` → annotated answer `Puerto Rico` (support idx 15, answer is a token span: True).
- Hop 2: raw `when was #1 declared a us territory` → rendered `when was #1 declared a us territory` → annotated answer `1898` (support idx 5, answer is a token span: True).

Supporting paragraph 5, title: History of Puerto Rico

In 1898, during the Spanish -- American War, Puerto Rico was invaded and subsequently became a possession of the United States. The first years of the 20th century were marked by the struggle to obtain greater democratic rights from the United States. The Foraker Act of 1900, which established a civil government, and the Jones Act of 1917, which made Puerto Ricans U.S. citizens, paved the way for the drafting of Puerto Rico's Constitution and its approval by Congress and Puerto Rican voters in 1952. However, the political status of Puerto Rico, a Commonwealth controlled by the United States, remains an anomaly.

Supporting paragraph 15, title: Kristina Lennox-Silva

Kristina Lennox-Silva (born April 24, 1985 in Fort Lauderdale, Florida) is a female freestyle and butterfly swimmer from Puerto Rico, who was born in the United States. During her college career she swam for Villanova University and was a multiple time Big East finalist as well earning her All-Big East status. She represented Puerto Rico at the 2008 Summer Olympics in Beijing, China and 2009 World Aquatics Championships in Rome, Italy. She is the sister of Douglas Lennox-Silva, who also competed as a swimmer at the 2008 Summer Olympics and 2009 World Championships.

One distractor, title: Albano Carrisi

Albano Carrisi (Italian: [alˈbaːno karˈriːzi]; born 20 May 1943), better known as Al Bano, is an Italian recording artist, actor, and winemaker. In 2016, he was awarded Albanian citizenship due to his close ties with the country.
