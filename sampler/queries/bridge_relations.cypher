// Find candidate relations in the target tier that bridge >=1 already-placed board word
// (creating an organic 5-for-4 red herring when 4 other disjoint tiles are chosen from r).
UNWIND $words AS word
MATCH (w:TextualForm {language: 'en', text: word})<-[:RelationMembership]-(r:Relation)
WHERE r.relation_type IN $relation_types
RETURN r.id AS id,
       r.relation_type AS relation_type,
       r.relation_key AS relation_key,
       r.label AS label,
       collect(DISTINCT w.text) AS bridge_words
