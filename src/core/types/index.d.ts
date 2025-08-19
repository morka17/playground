import { Context } from '../../src/utils/context';

declare module 'express-serve-static-core' {
  interface Request {
    context: Context;
  }
}