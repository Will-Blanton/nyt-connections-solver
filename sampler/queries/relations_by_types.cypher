// Fetch playable-degree Relation vertices for a given list of relation_types
// (used to seed Blue pools directly without touching 2-3 member or huge pools).
MATCH (r:Relation)
WHERE r.relation_type IN $relation_types
WITH r, COUNT { (r)-[:RelationMembership]->() } AS deg
WHERE deg >= 4 AND deg <= 150
RETURN r.id AS id,
       r.relation_type AS relation_type,
       r.relation_key AS relation_key,
       r.label AS label
