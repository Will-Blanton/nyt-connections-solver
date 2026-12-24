// Fetch candidate relations of the given types incident to a seed TextualForm.
// Anchor on the indexed (language, text) TextualForm vertex first to avoid scanning Relation.
MATCH (w:TextualForm {language: 'en', text: $text})<-[:RelationMembership]-(r:Relation)
WHERE r.relation_type IN $relation_types
RETURN r.id AS id,
       r.relation_type AS relation_type,
       r.relation_key AS relation_key,
       r.label AS label
