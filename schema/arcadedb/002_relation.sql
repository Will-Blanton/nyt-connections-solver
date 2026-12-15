CREATE VERTEX TYPE Relation IF NOT EXISTS;

CREATE PROPERTY Relation.id IF NOT EXISTS STRING
  (mandatory true, notnull true);
CREATE PROPERTY Relation.relation_type IF NOT EXISTS STRING
  (mandatory true, notnull true, min 1);
CREATE PROPERTY Relation.relation_key IF NOT EXISTS STRING
  (mandatory true, notnull true, min 1);
CREATE PROPERTY Relation.label IF NOT EXISTS STRING
  (mandatory true, notnull true, min 1);
CREATE PROPERTY Relation.created_at IF NOT EXISTS DATETIME
  (mandatory true, notnull true);
CREATE PROPERTY Relation.updated_at IF NOT EXISTS DATETIME
  (mandatory true, notnull true);

CREATE INDEX IF NOT EXISTS ON Relation (id) UNIQUE_HASH;
CREATE INDEX IF NOT EXISTS ON Relation (relation_type, relation_key) UNIQUE;

CREATE EDGE TYPE RelationMembership IF NOT EXISTS;
