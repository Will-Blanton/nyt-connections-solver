// Fetch all TextualForm members and edge evidence tags for a single Relation.
MATCH (r:Relation {id: $relation_id})-[m:RelationMembership]->(w:TextualForm)
RETURN w.text AS text, m.tags AS tags
