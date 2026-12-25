// Fetch all Relation vertices for a given list of relation_types (used to seed Blue pools directly).
MATCH (r:Relation)
WHERE r.relation_type IN $relation_types
RETURN r.id AS id,
       r.relation_type AS relation_type,
       r.relation_key AS relation_key,
       r.label AS label
