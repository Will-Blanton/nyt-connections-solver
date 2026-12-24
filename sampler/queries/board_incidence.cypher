// 1-hop bipartite incidence check over placed board words:
// returns every Relation touching >=2 placed words, along with its matched words and total degree.
UNWIND $words AS word
MATCH (w:TextualForm {language: 'en', text: word})<-[:RelationMembership]-(r:Relation)
WITH r, collect(DISTINCT w.text) AS matched_words
WHERE size(matched_words) >= 2
RETURN r.id AS id,
       r.relation_type AS relation_type,
       r.relation_key AS relation_key,
       r.label AS label,
       matched_words,
       COUNT { (r)-[:RelationMembership]->() } AS degree
