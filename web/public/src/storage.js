import {emptyDatabase} from './data.js';
import {validateDatabase} from './validation.js';
export const STORAGE_KEY='npu-lab.database.v1';
// UI uses only this async boundary. Replace with an API adapter for shared storage.
export class LocalRepository {
 async load(){const raw=localStorage.getItem(STORAGE_KEY);return raw?validateDatabase(JSON.parse(raw)):emptyDatabase();}
 async save(database){const validated=validateDatabase(database);localStorage.setItem(STORAGE_KEY,JSON.stringify(validated));}
 async export(database){return JSON.stringify(database,null,2);}
 async restore(text){const data=validateDatabase(JSON.parse(text));await this.save(data);return data;}
}
