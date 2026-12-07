//! The shared CLI and hosted MCP training tool contract.

use std::{collections::BTreeMap, sync::OnceLock};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::{
    transport::Req,
    util::{check_path_param, encode_segment},
    Client, Error, Result,
};

/// Versioned, loadable training command catalog generated from the API schema.
pub const CATALOG_JSON: &str = include_str!("agent-tools.json");

#[derive(Deserialize, Serialize)]
pub struct Catalog {
    pub version: u32,
    pub tools: Vec<Tool>,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Tool {
    pub name: String,
    pub title: String,
    pub description: String,
    pub operation_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cli: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub view: Option<String>,
    method: Method,
    path: String,
    input_schema: Value,
    arguments: Vec<Argument>,
    defaults: BTreeMap<String, Value>,
    pub annotations: Value,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
enum Method {
    Get,
    Post,
}

#[derive(Deserialize, Serialize)]
struct Argument {
    name: String,
    field: String,
    location: Location,
}

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
enum Location {
    Body,
    Header,
    Path,
    Query,
}

pub fn catalog() -> &'static Catalog {
    static CATALOG: OnceLock<Catalog> = OnceLock::new();
    CATALOG.get_or_init(|| serde_json::from_str(CATALOG_JSON).expect("generated agent catalog"))
}

impl Tool {
    pub fn find(name: &str) -> Option<&'static Self> {
        catalog().tools.iter().find(|tool| tool.name == name)
    }

    fn request(&self, input: &Map<String, Value>) -> Result<Req> {
        for name in input.keys() {
            if !self.arguments.iter().any(|arg| arg.name == *name) {
                return Err(Error::InvalidInput(format!("unknown argument: {name}")));
            }
        }
        let mut path = self.path.clone();
        let mut query = Vec::new();
        let mut body = Map::new();
        let mut key = None;
        for Argument {
            name,
            field,
            location,
        } in &self.arguments
        {
            let Some(value) = input.get(name).or_else(|| self.defaults.get(name)) else {
                if self.input_schema["required"]
                    .as_array()
                    .is_some_and(|fields| fields.iter().any(|field| field == name))
                {
                    return Err(Error::InvalidInput(format!("missing argument: {name}")));
                }
                continue;
            };
            let bad_value =
                |expected: &str| Error::InvalidInput(format!("{name} must be {expected}"));
            match location {
                Location::Path => {
                    let segment = value.as_str().ok_or_else(|| bad_value("a string"))?;
                    check_path_param(name, segment)?;
                    path = path.replace(&format!("{{{field}}}"), &encode_segment(segment));
                }
                Location::Query => {
                    let scalar = |item: &Value| match item {
                        Value::String(s) => Ok(s.clone()),
                        Value::Number(_) | Value::Bool(_) => Ok(item.to_string()),
                        _ => Err(bad_value("a string, number or boolean")),
                    };
                    if let Some(items) = value.as_array() {
                        for item in items {
                            query.push((field.clone(), scalar(item)?));
                        }
                    } else if !value.is_null() {
                        query.push((field.clone(), scalar(value)?));
                    }
                }
                Location::Header => {
                    key = Some(
                        value
                            .as_str()
                            .filter(|s| {
                                (1..=255).contains(&s.len())
                                    && s.bytes().all(|b| b.is_ascii_graphic())
                            })
                            .ok_or_else(|| bad_value("1 to 255 visible ASCII characters"))?,
                    );
                }
                Location::Body => {
                    body.insert(field.clone(), value.clone());
                }
            }
        }

        let mut req = match self.method {
            Method::Get => Req::get(path),
            Method::Post => Req::new(reqwest::Method::POST, path),
        }
        .key(key)
        .query(query);
        if !body.is_empty() {
            req = req.json(Value::Object(body));
        }
        Ok(req)
    }

    /// Check the argument envelope locally. The API validates the operation's full schema.
    pub fn validate(&self, input: &Map<String, Value>) -> Result<()> {
        self.request(input).map(|_| ())
    }

    /// Call the named operation using the client's configured server and credential.
    pub async fn call(&self, client: &Client, input: &Map<String, Value>) -> Result<Value> {
        client.t().json(self.request(input)?).await
    }
}
