# Cluster case studies, CLINC150 seed 0, step 1 (#50)

Samiksha (`is-sami`). Written from the review packet `docs/review_packets/case_studies_step1_seed0.md`, opened after the #34 ratings were submitted. The packet explains how the 20 clusters were chosen: the 10 most helped and the 10 most hurt by the selection number (change in member purity minus the no-replacement counterfactual), at most 4 per run on each side. They are the extremes of one measure, not a random sample. "Left" and "arrived" below are read from the packet's samples of up to 10 members. Context: `docs/results/synthesis.md` section 9.

## Helped

### Helped 1: Qwen3-4B, old prompt, cluster 92

The cluster was a mixture of requests to change the volume and speed of the AI assistant, and of changing songs.
The summary mentions both the volume and the speed change requests.
Although the summary mentions the change_speed intent, the 10 sampled members among the 75 that left all have the gold intent change_speed. The newly arrived members are all about the change_volume intent.
Helped because the change_speed members moved to another change_speed cluster.

### Helped 2: extractive (LSA), cluster 73

The cluster is a mixture of inquiries about vaccination, insurance, changing health plans and getting directions.
The summary covers inquiries about insurance coverage, its benefits, and vaccination requirements for travel. It misses the directions inquiry.
Although the summary mentions the health coverage inquiry, the sample of members that left shows that they were about insurance and health plan inquiries. The arrived members are about vaccination requirements for a trip and ingredient substitution. Ingredient substitution probably doesn't belong in this cluster.
Helped because it separated the health coverage questions from the simple vaccination requirement questions.

### Helped 3: Qwen3-4B, old prompt, cluster 46

The cluster is a mixture of distance, time taken for travel, fuel economy of a car, time zone of the destination, and inquiries about the number of luggage items and lost luggage.
The summary is a question in itself, which doesn't represent its members and doesn't have a meaningful intent.
76 out of 77 members left the cluster. A large number of members arrived, 209, which are mostly about calendar updates and event information sent about travel.
Helped because the summary is a bad summary with no actual meaning, and the previous members left for more specific categories.

### Helped 4: Qwen3-0.6B, old prompt, cluster 60

The cluster is a mixture of inquiries about the make year, the manufacturing company and the place of origin.
The summary is about the purpose of creation.
Members about the place and date of origin left and went to a cluster about where_are_you_from. A small numbers of members arrived which are about the manufacturing company.
Helped because the members that left were mostly about the place of the manufacturer and not about the purpose of creation.

### Helped 5: Qwen3-4B, old prompt, cluster 129

The cluster is about current location, traffic conditions and traffic time.
The summary is about travel alerts for different countries and regions. It doesn't give information about the traffic at a location.
Most members that left (shown in sample) are about traffic conditions at a specific place. The arrived members are mostly about travel advisories for a country, which is what the summary describes.
Helped because the intent of the arrived members matches the summary and that of the members that left doesn't.

### Helped 6: Qwen3-4B, clearer prompt, cluster 134

The cluster is about changing accent, changing user name, making calls and sharing location.
The summary is about changing the user name or AI name and setting a call reminder.
The members that left the cluster are mostly about changing accent, which the summary missed. The arrived members are about calling with a different name.
Helped because the members missed by the summary left the cluster and others arrived.

### Helped 7: Qwen3-0.6B, old prompt, cluster 123

The cluster is about restaurant and hotel reservations, restaurant reviews, language translation and calories in food.
The summary is a translation of "I am a tourist" into Mongolian.
The members that left are about restaurant reservations and restaurant reviews, while the members that arrived are also about reservations.
Helped because the members that left were not represented by the summary and went to a cluster that represents them better. However, the summary also doesn't represent the members that arrived.

### Helped 8: Qwen3-0.6B, old prompt, cluster 6

The cluster is about jokes on different subjects.
The summary is about fun facts.
The members that left are mostly about jokes. Some of the members that arrived are about fun facts on various subjects and travel.
Helped because the tell_joke members left the cluster to join a better-matching cluster.

### Helped 9: Qwen3-0.6B, old prompt, cluster 27

The cluster is about asking the AI assistant to update a playlist.
The summary asks for the name of the song currently playing.
Most members that left the cluster were about playing a specific song. The arrived members are a mix of playlist updates, account, and shopping.
Helped because the members about playing songs left the cluster. However, the summary is not about the members shown in the sample, and the arrived members are also a mix.

### Helped 10: Qwen3-1.7B, old prompt, cluster 132

The cluster is about sending a text, ordering checks by mail, and the delivery timeline.
The summary is about ordering checks and their delivery time.
Members with the gold intent text left the cluster because they were not included in the summary. Most arrived members are about checkbooks.
Helped because the text members left, as the summary missed them, and the arrived members mostly have the same intent as the summary.

## Hurt

### Hurt 1: Qwen3-4B, old prompt, cluster 80

The cluster is 98% about roll_dice, with only three members about other intents.
The summary misses everything about the members and misses the intent entirely.
All the members, 132 out of 132, left the cluster. The arrived members are a mix of things from different clusters.
Hurt because the summary is a question about the clustering in general.

### Hurt 2: Qwen3-4B, old prompt, cluster 29

The cluster is mostly about playing the next song.
The summary is about ways to request the next song.
Members with the gold intent next_song left the cluster and went to what_song, a cluster about naming the song that is playing. The arrived members are mostly about updating the playlist.
Hurt because the original members were about the next song, but the summary changed the meaning of the request, so the cluster was scattered.

### Hurt 3: Qwen3-4B, old prompt, cluster 15

The cluster is mostly about payday, income and bill due dates.
The summary is about payday.
16 members, mostly about the last payday, left the cluster. A large number of members, mostly about income and bill due dates, arrived; these are not covered by the summary.
Hurt because a mix of income and due-date inquiries arrived in the cluster, and the summary only mentions payday.

### Hurt 4: Qwen3-0.6B, old prompt, cluster 8

The cluster is mostly about the age of the AI.
The summary is "How old are you?".
Some members about age left the cluster. A large number of members about where the assistant was made and how old it is arrived.
Hurt because it created a mix of where the assistant was made and how old it is, while the cluster was mostly about age before.

### Hurt 5: Qwen3-1.7B, old prompt, cluster 133

The cluster is about resetting to the original settings.
The summary is about resetting to the original settings.
Some members with the gold intent reset_settings left the cluster. A large number of members arrived that are not about resetting settings but about location.
Hurt because related members left and unrelated members arrived.

### Hurt 6: Qwen3-1.7B, old prompt, cluster 53

The cluster is about changing accent, changing language and translation.
The summary is about changing the accent to a male British one.
2 members about changing language left the cluster. A mix of members with varying intents arrived in the cluster.
Hurt because a mix of unrelated members arrived in the cluster.

### Hurt 7: Qwen3-0.6B, old prompt, cluster 89

The cluster is about scheduling maintenance for the vehicle.
The summary is about scheduling maintenance for a vehicle.
Members with the gold intent matching the summary ended up leaving the cluster. The arrived members are mostly about tasks to be done.
Hurt because the members matching the summary left the cluster, and new group of members arrived that are far from the summary.

### Hurt 8: Qwen3-4B, clearer prompt, cluster 26

The cluster is mostly about saying goodbye (81%).
The summary is about saying goodbye in different languages.
Allmost all the members, 52 out of 53 members left the cluster, while members with queries about translation and travel arrived.
Hurt because different members, related to travel and language translation, arrived; they do not match the summary.

### Hurt 9: Qwen3-4B, old prompt, cluster 20

The cluster is about shopping, purchase orders and to-do lists.
The summary is about retrieving the whole list and performing actions related to shopping and ordering.
Most members related to the shopping list ended up leaving the cluster. The new members that arrived mostly have the gold intent todo_list.
Hurt because the members about shopping were removed and only to-do list members were added to the cluster.

### Hurt 10: Qwen3-0.6B, old prompt, cluster 11

The cluster is about connecting to the phone and making calls.
The summary is about finding the phone.
The members about connecting to the phone left the cluster. New members about calories, ingredient substitution and food arrived.
Hurt because the summary doesn't represent the newly arrived members.

## Across the 20 cases

The helped cases were mostly about the members leaving the cluster for better representation. In the cases with bad summaries, especially Helped 3 and Helped 7, where the summary missed the whole intent, the members simply left the cluster to align with better-matching intent. For a summary that properly represents a subset of its members it was observed that unrepresented members leave the cluster and there's only minimal arrival.

The hurt cases mostly started with a good group of members, majority of whom matched the summary, but they ended up leaving and a mix of large number of members arrive in the cluster. In every cases a large number of member arrived to the cluster, clearly changing the intent of the cluster. In cases where the summary represented its members perfectly like Hurt 3, 4, 5 and 6, small number members ended up leaving but still arrival of large number of members reduced the quality of cluster. In cases where the summaries miss the intent of large number of member like in case Hurt 8, 9 and 10, almost all members endup leaving the cluster dividing a correctly grouped members.
