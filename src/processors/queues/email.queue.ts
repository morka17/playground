import { Queue } from 'bullmq';
import envConfig from '../../config/env.config';
import { EmailJobData } from '../../core/types/email.types';



export const emailQueue = new Queue<EmailJobData>('email-queue', {
  connection: {
    host: envConfig.redisHost || '127.0.0.1',
    port: Number(envConfig.redisPort) || 6379,
    password: envConfig?.redisPassword ?? "",
    username: envConfig?.redisUsername ?? ""
  },
}); 